"""Tests use only synthetic images, including marks with no assigned name."""

import torch
import pytest
from radial.ilm.mentor import projection, Link, centered, transfer, Mentor, match
from radial.ilm.prediction import Views
from radial.stream_glance import Selector
from radial.stream_image_pointer import Page


def test_projection_isometry_and_seed():
    p = projection()
    assert p.shape == (1024, 64)
    assert torch.equal(p, projection())
    assert torch.equal(p.T @ p, torch.eye(64))
    q = projection(8, 8)
    assert torch.allclose(q @ q.T, torch.eye(8), atol=1e-6)
    with pytest.raises(ValueError):
        projection(60, 30)


def test_ragged_alignment():
    torch.manual_seed(45)
    links = [Link.of(6, [(0, 2), (1, 3), (1, 2), (4, 5), (5, 5)]), Link.of(2, [(0, 2)])]
    start = [1, 5]
    v = links[0].matrix()
    assert torch.equal(v[1], torch.tensor([1, 1, 1, 0, 0]) / 3)
    assert torch.equal(v[3], torch.zeros(5))
    basis = projection(8, 4)
    e, f = torch.randn(2, 2, 9, 8, requires_grad=True)
    out = transfer(e, f, links, start, basis)
    assert not out.requires_grad
    for i, (k, s) in enumerate(zip(links, start, strict=True)):
        x = k.matrix()
        z = x @ (e - f)[i, s : s + k.entries]
        ref = centered(z[None], (x.sum(1) > 0)[None], basis)
        torch.testing.assert_close(out[i, : k.width], ref[0], atol=2e-6, rtol=1e-5)
        assert not out[i, k.width :].count_nonzero()
    assert not out[1].count_nonzero() and not out[0, [3, 5]].count_nonzero()
    with pytest.raises(ValueError):
        Link.of(3, [(1, 4)])
    with pytest.raises(ValueError):
        transfer(e, f, links, [8, 1], basis)


def test_invariances():
    k = Link.of(4, [(0, 1), (1, 2), (2, 3), (3, 4)])
    x = torch.arange(40).view(1, 5, 8).float().square()
    y = x.flip(-1)
    a = projection(8, 5)
    z = transfer(x, y, [k], [1], a)
    moved = x + torch.tensor([1, 5, -5, 18, 0, 4, 7, 3])
    moved[:, 0] += 850
    assert torch.equal(z, transfer(moved, y, [k], [1], a))
    assert torch.equal(-z, transfer(y, x, [k], [1], a))
    assert transfer(moved, x, [k], [1], a).count_nonzero() == 0
    assert not transfer(x, y, [Link.of(5, [])], [0], a).count_nonzero()


def test_empty_teacher_and_stop():
    src = torch.randn(2, 4, 64, requires_grad=True)
    zero = torch.zeros_like(src)
    v = torch.ones(2, 4, dtype=torch.bool)
    score, count = match(Views(src, zero, src, v))
    score.backward()
    assert score == 0 and count[0] == 0 and count[2] == 8 and not src.grad.count_nonzero()
    assert match(Views(src, src, zero, v))[0].abs() < 1e-5


def sample():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    ids = torch.arange(2, 48).view(2, 23)
    blank = torch.zeros(2, 23, dtype=torch.bool)
    blank[:, 5:11] = True
    bank = torch.randn(49, 256, requires_grad=True)
    return (
        Page(
            ids,
            torch.randint(256, (2, 23, 18), dtype=torch.uint8),
            None,
            torch.tensor([[3, 17], [3, 17]]),
        ),
        bank,
        blank,
        torch.randn(2, 23, 64, requires_grad=True),
    )


@pytest.mark.parametrize("condition", ["hidden", "detached", "visible", "moved"])
def test_gradient_path(condition):
    page, bank, mask, target = sample()
    f = Mentor(Selector("shift")).eval()
    assert sum(p.numel() for p in f.parameters()) == 381666 + 16704
    views = f(page, bank, mask, target, condition)
    p, z, partner, h = views
    assert not z.requires_grad and not partner.requires_grad
    assert not z[:, :3].count_nonzero() and not z[:, 20:].count_nonzero()
    index = 11 if condition == "moved" else 3
    assert torch.equal(z[:, 3], target[:, index])
    loss, data = match(views)
    loss.backward()
    assert data[0] == 12 and data[2] == 12
    assert target.grad is None and f.head[-1].weight.grad.abs().sum() > 0
    assert (bank.grad.abs().sum().item() == 0) == (condition == "detached")
    assert (bank.grad[page.source[mask]].abs().sum().item() > 0) == (condition == "visible")
    assert (f.reader.field.eye[0].weight.grad.abs().sum().item() == 0) == (condition == "detached")
    mask[:, 0] = True
    with pytest.raises(RuntimeError):
        f(page, bank, mask, target, condition)
