import pytest
import torch
from radial.ilm.interaction import difference, pool, Interaction, Signals, cosine, MODES
from radial.stream_image_pointer import Page, INTERVAL
from radial.stream_glance import Selector


def test_projection_removes_main_effects():
    h = torch.randn(5, 2, 2, 7, dtype=torch.double)
    shift = torch.randn(5, 1, 2, 7, dtype=torch.double) + torch.randn(5, 2, 1, 7, dtype=torch.double)
    d = difference(h)
    projected = h - h.mean(1, keepdim=True) - h.mean(2, keepdim=True) + h.mean((1, 2), keepdim=True)
    torch.testing.assert_close(d, difference(h + shift))
    torch.testing.assert_close(d / 4, projected[:, 0, 0])
    torch.testing.assert_close(-d / 4, projected[:, 1, 0])
    torch.testing.assert_close(d, -difference(h.flip(1)))
    torch.testing.assert_close(d, difference(h.flip((1, 2))))
    torch.testing.assert_close(torch.sum(projected**2), torch.sum(d**2) / 4)


def test_prefixes_and_wrap():
    h = torch.full((2, 12, 1), float("nan"))
    h[0, 2:9, 0] = torch.arange(7).float()
    h[1, 4:11, 0] = torch.arange(10, 17).float()
    sizes = torch.tensor([[2, 7], [4, 7]])
    ids = torch.tensor([2 * 96 + 1, 8 * 96 + 2])
    x = pool(h, sizes, ids)
    assert x.shape == (1, 2, 2, 1)
    assert x.flatten().tolist() == [0.5, 5.0, 10.5, 15.0]
    assert pool(h, sizes, ids, displace=True).flatten().tolist() == [3.5, 1.0, 13.5, 11.0]
    with pytest.raises(RuntimeError):
        pool(h, sizes, torch.tensor([3 * 96 + 3, 8 * 96 + 2]))
    ids = torch.tensor([3 * 96 + 3, 9 * 96 + 1])
    assert pool(h, sizes, ids, displace=True).flatten().tolist() == [3.75, 1.5, 13.75, 11.5]


def test_gradients_and_floor():
    x = torch.randn(3, 2, 2, 2, 11, requires_grad=True)
    y = torch.randn_like(x)
    z = torch.randn_like(x)
    case = Signals(x, y, z)
    for mode in MODES:
        g = torch.autograd.grad(case.loss(mode), x)[0]
        assert torch.isfinite(g).all() and torch.any(g)
        if mode != "whole":
            torch.testing.assert_close(g.sum(2), torch.zeros_like(g.sum(2)))
    assert cosine(torch.zeros_like(x), x).count_nonzero() == 0
    assert Signals(x, x, z).loss("interaction").item() == pytest.approx(0.0, abs=2e-7)


def fixture(n):
    sizes = torch.tensor([[3, 17], [5, 17]] * n)
    page = Page(
        torch.ones((n * 2, 28), dtype=torch.int32),
        torch.zeros((n * 2, 28, 18), dtype=torch.uint8),
        None,
        sizes,
    )
    return page, torch.tensor([(3 + 2) * INTERVAL, (5 + 7) * INTERVAL] * n)


@pytest.mark.parametrize("mode", MODES)
def test_training_only(mode):
    net = Interaction(Selector("shift")).train()
    torch.manual_seed(204)
    p, y = fixture(4)
    doc, t = fixture(2)
    table = torch.rand(3, 256)
    state = torch.get_rng_state()
    raw = net.reader(p, table)
    torch.set_rng_state(state)
    logits, h = net.read(p, table)
    torch.testing.assert_close(logits, raw, rtol=0, atol=0)
    rec = net.signals(h, p.sizes, y, doc, t, table, mode=mode)
    loss = rec.loss(mode)
    with torch.no_grad():
        assert rec.metrics().shape == (5,)
        assert rec.original.shape == (2, 2, 2, 2, 64)
    loss.backward()
    assert not net.target.training and all(k.grad is None for k in net.target.parameters())
    assert (all(k.grad is None for k in net.reader.parameters())) == (mode == "detached")
    assert all(k.grad is not None and torch.isfinite(k.grad).all() for k in net.project.parameters())
    with torch.no_grad():
        net.reader.length.add_(10.0)
    net.advance(0.5)
    torch.testing.assert_close(net.target.length, net.reader.length - 5)
