import torch
import pytest
from radial.ilm import prediction as p
from radial.stream_glance import Selector
from radial.stream_image_pointer import Page
from radial.stream_visual_quotation import blank_question


def example():
    torch.set_num_threads(1)
    torch.manual_seed(33242)
    ids = torch.arange(1, 2 * 23 + 1).view(2, 23)
    bank = torch.randn(48, 256)
    bank[0] = 0
    return Page(
        ids, torch.randint(256, (2, 23, 18), dtype=torch.uint8), None, torch.tensor([[3, 17], [3, 17]])
    ), bank


def test_addresses_repeats():
    sizes = torch.tensor([[3, 5], [3, 5], [5, 1], [5, 1], [2, 19], [2, 19]])
    z = p.blocks(sizes, 21, True)
    assert torch.equal(z[0::2], z[1::2])
    assert z[:2, 3:8].all() and z[2:4, 5].all()
    assert not z[:2, :3].any() and not z[:4, 8:].any()
    assert (z[-2:, 2:10] == z[-2:, 2:3]).all() and z.any(1).all()
    with pytest.raises(ValueError):
        p.blocks(sizes[:-1], 21, True)
    with pytest.raises(RuntimeError):
        p.blocks(sizes, 20, True)


def test_no_hidden_pixels_or_repeats_leak():
    pg, bank = example()
    h = p.blocks(pg.sizes, 23, True)
    model = Selector("shift").eval()
    bank.requires_grad_(True)
    x = p.masked_states(model, pg, bank, h)
    x.square().sum().backward()
    assert bank.grad[pg.source[h]].count_nonzero() == 0
    assert bank.grad[pg.source[:, :3]].abs().max() > 0
    side = pg.layout.clone()
    side[..., 8:] = 255 - side[..., 8:]
    fake = pg._replace(source=pg.source.masked_fill(h, len(bank) - 1), layout=side)
    with torch.no_grad():
        assert not torch.allclose(model.states(pg, bank), model.states(fake, bank))
        assert torch.equal(x, p.masked_states(model, fake, bank, h))
        zeros = torch.zeros_like(h)
        assert torch.equal(
            p.masked_states(model, pg, bank, zeros),
            model.states(pg._replace(layout=torch.nn.functional.pad(pg.layout[..., :8], (0, 10))), bank),
        )
    h[0, 0] = True
    with pytest.raises(RuntimeError):
        p.masked_states(model, pg, bank, h)


def test_displaced_stays_in_passage():
    x = torch.arange(3 * 11).reshape(3, 11, 1).float()
    sizes = torch.tensor([[3, 5], [2, 8], [1, 1]])
    perm = p.displace(x, sizes)
    for old, new, (q, n) in zip(x, perm, sizes):
        assert torch.equal(old[:q], new[:q]) and torch.equal(old[q + n :], new[q + n :])
        assert torch.equal(old[q : q + n].roll(-int(n // 2), 0), new[q : q + n])


def test_shared_target_and_detached_gradient():
    pg, b = example()
    learner = p.Predictor(Selector("shift")).train()
    assert not learner.target.training and learner.reader.training
    h = p.blocks(pg.sizes, 23, True)
    t = learner.target
    with torch.no_grad():
        a = t.states(pg, b)
        z = t.states(blank_question(pg), b)
    for mode in p.MODES:
        learner.zero_grad(set_to_none=True)
        v = learner(pg, b, h, True, mode)
        expected = a if mode == "whole" else (a - z)
        if mode != "same":
            expected = expected.flip(0)
        if mode == "displaced":
            expected = p.displace(expected, pg.sizes)
        assert torch.equal(v.target, expected)
        loss, m = p.losses(v)
        torch.testing.assert_close(loss, (1 - p.cosine(v.prediction[h], v.target[h])).mean())
        assert m[0] == h.sum() and m[3] == 0
        loss.backward()
        assert all(w.grad is None for w in t.parameters())
        assert learner.head[-1].weight.grad.norm() > 0
        assert bool(learner.reader.field.eye[0].weight.grad.norm() > 0) == (mode != "detached")
    with torch.no_grad():
        a = next(t.parameters()).clone()
        w = next(learner.reader.parameters())
        w.add_(0.123)
        learner.advance(0.25)
        torch.testing.assert_close(next(t.parameters()), 0.25 * a + 0.75 * w)
    assert learner.reader.dimensions()["total"] == 381666


def test_zero_target():
    a = torch.randn((2, 3, 64), requires_grad=True)
    x = torch.zeros_like(a)
    loss, m = p.losses(p.Views(a, x, x, torch.ones(2, 3, dtype=torch.bool)))
    loss.backward()
    assert loss == 1 and m[-1] == 6 and a.grad.abs().max() == 0
