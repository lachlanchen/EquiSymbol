from itertools import product

import pytest
import torch
from radial.stream_image_pointer import INTERVAL, Page, Pointer, joint, marginal


def reference(a, b, q, k, prior, left, total):
    n, t, d = q.shape
    i = torch.arange(t)
    valid = (i[None, :, None] >= left[:, None, None]) & (i[None, None, :] < total[:, None, None])
    scores = (q @ k.transpose(1, 2)) * (d**-0.5) + a[..., None] + b[:, None, :]
    w = len(prior)
    padded = torch.nn.functional.pad(scores.masked_fill(~valid, -torch.inf), (0, w), value=-torch.inf)
    return (padded[:, i[:, None], i[:, None] + torch.arange(w)] + prior).flatten(1)


@pytest.mark.parametrize("t", [2, 5, 48, 95, 96, 97, 191, 192, 193, 960])
def test_endpoint_logits_and_gradient(t):
    torch.manual_seed(1203)
    args = [
        torch.randn(*shape, requires_grad=True)
        for shape in ((2, t), (2, t), (2, t, 32), (2, t, 32), (96,))
    ]
    left = torch.tensor([1, max(1, t // 8)])
    total = torch.tensor([t, max(2, t - 30)])
    ours = joint(*args, left, total)
    full = reference(*args, left, total)
    torch.testing.assert_close(ours, full)
    assert torch.equal(ours.argmax(1), full.argmax(1))
    probe = [torch.autograd.grad(x.logsumexp(1).sum(), args) for x in [ours, full]]
    for fast, dense in zip(*probe, strict=True):
        torch.testing.assert_close(fast, dense, rtol=2e-5, atol=2e-6)


def test_event_probability_all_and_only_the_correct_positions():
    v = torch.tensor([0.15, 0.15, 0.24, 0.46], dtype=torch.float64, requires_grad=True)
    outcome = marginal(v.log().unsqueeze(0), torch.tensor([[0, 2, -1]]))
    assert torch.allclose(outcome.exp(), v.new_tensor([1 / 0.39]))
    outcome.backward()
    torch.testing.assert_close(v.grad, v.new_tensor([1 - 1 / 0.39, 1, 1 - 1 / 0.39, 1]))


def test_boundaries_and_ties():
    t = 197
    left = torch.tensor([101, 190])
    total = torch.tensor([197, 194])
    a = torch.zeros(2, t)
    k = torch.zeros(2, t, 32)
    law = joint(a, a, k, k, torch.zeros(96), left, total)
    ok = torch.zeros_like(law, dtype=torch.bool)
    for case in range(2):
        for i, j in product(range(int(left[case]), int(total[case])), range(1, 97)):
            if i + j <= int(total[case]):
                ok[case, i * 96 + j - 1] = True
    assert torch.equal(law.isfinite(), ok)
    assert law.argmax(-1).tolist() == [101 * 96, 190 * 96]


@pytest.mark.parametrize("arm", ["image", "native", "partner"])
def test_actual_network_padding_and_suppression(arm):
    torch.manual_seed(125395)
    model = Pointer(arm).eval()
    shape = model.dimensions()
    assert shape["effective"] + shape["inactive"] == shape["stored"]
    x = torch.randint(1, 10, (2, 134), dtype=torch.int32)
    a = torch.randint(0, 256, (2, 134, 48), dtype=torch.uint8)
    v = torch.randn(10, 384)
    lengths = torch.tensor([[19, 107], [7, 2]])
    attention = torch.randint(0, 256, (2, 134, model.width), dtype=torch.uint8) if model.width else None
    page = Page(x, a, attention, lengths)
    with torch.inference_mode():
        z = model(page, v)
        suppressed = model(page, v, suppress=True)
        if model.width:
            assert not torch.equal(z, suppressed)
        else:
            assert torch.equal(z, suppressed)
        x[0, 126:] = 5
        a[0, 126:] = 33
        torch.testing.assert_close(z, model(page, v))
        assert torch.isfinite(z).any(1).all()
        assert z[1].isfinite().sum() == 3
        assert all(z[j, : int(k) * INTERVAL].isneginf().all() for j, k in enumerate(lengths[:, 0]))
        assert torch.allclose(z.softmax(1).sum(-1), torch.ones(2))
    model.train()
    loss = marginal(model(page, v), torch.tensor([[19 * 96, 21 * 96], [7 * 96, -1]])).mean()
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
