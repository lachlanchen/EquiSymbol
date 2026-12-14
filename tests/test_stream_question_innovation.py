import pytest
import torch
from torch.nn import functional as F
from radial.stream_image_pointer import Page
from radial.stream_glance import Selector
from radial.stream_question_innovation import Admission, innovations


def toy(b=3, n=11, d=5):
    g = torch.Generator().manual_seed(910)
    k, v = (torch.randn((b, n, d), dtype=torch.float64, generator=g) for _ in range(2))
    return F.normalize(k, dim=-1), v.tanh(), torch.arange(1, b + 1, dtype=torch.int64)


def test_refit_every_passage_cell():
    k, v, q = toy()
    y, d, s = innovations(k, v, q, "ridge")
    assert (s >= 0).all() and (s <= 1 + 1e-12).all()
    # Independent augmented least squares. No Gram solver in the oracle.
    for row, n in enumerate(q):

        def fit(marks, values):
            a = torch.cat((marks, torch.eye(k.shape[-1], dtype=k.dtype)))
            b = F.pad(values, (0, 0, 0, k.shape[-1]))
            u = torch.linalg.lstsq(a, b, driver="gelsd").solution
            return u, (a @ u - b).square().sum(0)

        marks, values = k[row, :n], v[row, :n]
        u, prev = fit(marks, values)
        torch.testing.assert_close(y[row], k[row] @ u, rtol=1.0e-10, atol=1.0e-11)
        for t in range(n, k.size(1)):
            _, actual = fit(
                torch.cat((marks, k[row, t : t + 1])), torch.cat((values, v[row, t : t + 1]))
            )
            torch.testing.assert_close(actual - prev, d[row, t].square(), rtol=1.0e-10, atol=1.0e-11)


@pytest.mark.parametrize("method", ["ridge", "scalar"])
def test_question_permutation_and_noninterference(method):
    k, v, q = toy()
    x = innovations(k, v, q, method)
    for r, n in enumerate(q):
        k[r, :n], v[r, :n] = k[r, :n].flip(0), v[r, :n].flip(0)
    v[:, -1].mul_(19)
    z = innovations(k, v, q, method)
    for y, a in zip(x, z):
        torch.testing.assert_close(y[:, 3:-1], a[:, 3:-1])
    assert not torch.equal(x[1][:, -1], z[1][:, -1])


def test_zero_and_repeated_keys():
    k, v, q = toy()
    k[0] = 0
    k[-1, 1:] = k[-1, 0].clone()
    v[-1, 1:] = v[-1, 0].clone()
    y, d, s = innovations(k, v, q, "ridge")
    assert not s[0].any() and not y[0].any() and torch.equal(v[0], d[0])
    torch.testing.assert_close(y[-1], v[-1] * 3 / 4)
    torch.testing.assert_close(s[-1], torch.full_like(s[-1], 1 / 4))
    assert not torch.allclose(y[-1], innovations(k, v, q, "scalar")[0][-1])


def test_distinct_keys():
    k, v, q = toy(1, 6, 3)
    k[0, :3] = torch.eye(3)
    q.fill_(3)
    for a, b in zip(innovations(k, v, q, "ridge"), innovations(k, v, q, "scalar")):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("method", ["ridge", "scalar"])
def test_gradients(method):
    k, v, q = toy(2, 6, 3)
    assert torch.autograd.gradcheck(
        lambda a, b: innovations(a, b, q, method),
        (k.requires_grad_(), v.requires_grad_()),
        fast_mode=True,
    )


def test_reader_zero_update_and_budget():
    torch.manual_seed(12)
    n = torch.tensor([[4, 13], [3, 18]])
    page = Page(
        torch.randint(1, 12, (2, 29)), torch.randint(0, 256, (2, 29, 18), dtype=torch.uint8), None, n
    )
    bank = torch.rand(12, 256)
    old = Selector("shift").eval()
    ridge, scalar = (Admission(m).eval() for m in ("ridge", "scalar"))
    for net in (ridge, scalar):
        for new in net.load_state_dict(old.state_dict(), strict=False).missing_keys:
            assert new.startswith("extension.")
        assert torch.equal(old(page, bank), net(page, bank))
        logits = net(page, bank)
        logits[torch.isfinite(logits)].square().mean().backward()
        assert net.extension.write.weight.grad.abs().sum() > 0
        assert net.dimensions()["total"] == 381666 + 64 * 32 + 114 * 96 + 97 * 64 == 400866
    assert all(torch.equal(a, b) for a, b in zip(ridge.parameters(), scalar.parameters(), strict=True))
