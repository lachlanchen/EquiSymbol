from itertools import product
import torch
from equisymbol.visual_dialogue import caption_order as m
from research.paired_ink import lessons, questions


def test_sum_over_every_pair():
    g = torch.Generator().manual_seed(12)
    shape = torch.randn(4, 5, dtype=torch.float64, generator=g).softmax(1)
    sites = torch.randn(4, 19, 3, dtype=torch.float64, generator=g).softmax(1)
    flip = torch.tensor([0.0, 0.2, 0.5, 1.0], dtype=shape.dtype)
    got = m.sequence(shape, sites, flip)
    expected = torch.zeros_like(got)
    expected[:, :3] = shape[:, :3]
    for n, i, j, k in product(range(4), range(19), range(19), range(2)):
        mass = shape[n, 3 + k] * sites[n, i, 0] * sites[n, j, k + 1]
        a = 0.5 if i == j else (1 - flip[n] if i < j else flip[n])
        expected[n, 3 + k * 2] += a * mass
        expected[n, 4 + k * 2] += (1 - a) * mass
    torch.testing.assert_close(got, expected, atol=2e-15, rtol=0)
    torch.testing.assert_close(got.sum(1), torch.ones_like(flip))


def test_network_mask_loss():
    torch.manual_seed(10)
    net = m.Question()
    assert sum(x.numel() for x in net.parameters()) <= 200000
    X = torch.randn((4, 64, 16, 16))
    n = torch.tensor([57, 8, 33, 19])
    out = net(X, n)
    for i, k in enumerate(n.tolist()):
        single = net(X[i : i + 1, :k], torch.tensor([k]))
        for y, x in zip(out[:3], single[:3]):
            torch.testing.assert_close(y[i], x[0], atol=1e-6, rtol=1e-5)
        assert not out[3][i, k:].any()
    v = m.loss(
        out,
        torch.tensor([1, 3, 4, 0]),
        torch.tensor([0, 3, 5, 6]),
        torch.tensor([0, 1, 0, 1]),
    )
    v.backward()
    assert all(
        torch.isfinite(x.grad).all() and x.grad.norm() > 0 for x in net.parameters()
    )


def test_authored_controls():
    assert m.UNITS == lessons.FORMS and m.LOC == lessons.LOC
    for i in range(64):
        r = list(questions.panel(i))
        assert len(r) == 30 and len(list(questions.panel(i, True))) == 8
        for j in range(6, len(r), 2):
            a, b = r[j : j + 2]
            assert all(
                a[k] == b[k] for k in ("pair", "face", "unit", "language", "address")
            )
            assert a["order"] == b["order"][::-1] and a["prompt"] != b["prompt"]
    assert len({lessons.fold(x["question"]) for x in lessons.lessons(2048)}) == 2048
