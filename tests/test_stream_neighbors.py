import numpy as np
import pytest
import torch
from research.prepare_stream_neighbors import Part, twins, owned_sites, check
from research.train_stream_regions import objective as previous
from research.stream_neighbor_loss import grid_labels, objective


def test_permutation_of_actual_pixel_blocks():
    rng = np.random.default_rng(17)
    base = rng.integers(220, 256, (31, 96), dtype="u1")
    blocks = [Part(rng.integers(10, 100, (31, i), dtype="u1"), (0, 0, i, 31)) for i in [10, 7, 14]]
    chars = [Part(rng.integers(0, 255, (31, i), dtype="u1"), None) for i in [13, 19]]
    a, p, b, q, count = twins(base, 4, blocks, chars, 1)
    assert count == 3 and p != q and owned_sites(q)
    assert np.array_equal(np.sort(a.ravel()), np.sort(b.ravel()))
    assert np.array_equal(a[:, :4], base[:, :4])
    b[0, q[0][0]] = 222
    with pytest.raises(ValueError):
        check(a, b, p, q)
    with pytest.raises(ValueError):
        twins(base, 85, blocks, chars, 1)


def test_bad_projection():
    assert not owned_sites([(1, 0, 2, 3), (2, 0, 3, 3)])
    assert not owned_sites([(4, 0, 5, 12), (5, 0, 17, 12)])
    assert owned_sites([(1, 0, 2, 3), (5, 0, 6, 3)])
    rows = torch.tensor([[[4, 0, 5, 12], [5, 0, 17, 12]]])
    m, d, w, n, v = grid_labels(rows, 4, 5)
    assert m[0, 0, 1] and d[0, 0, 0, 1] == 1 and n.tolist() == [[0, 9]] and v.all()
    _, t = objective((torch.zeros(1, 4, 5), torch.zeros(1, 4, 5), torch.ones(1, 4, 4, 5)), rows)
    assert t[-1] == 1
    with pytest.raises(ValueError):
        grid_labels(torch.zeros(3, 4), 1, 2)


@pytest.mark.parametrize("with_ink", [True, False])
def test_singleton_loss_and_all_original_gradients(with_ink):
    torch.manual_seed(17)
    h, w = 25, 48
    xyz = [torch.randn(6, h, w), torch.randn(6, h, w), torch.rand(6, 4, h, w) * 20]
    for p in xyz:
        p.requires_grad_()
    boxes = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 192, 100],
            [11, 23, 12, 24],
            [62, 30, 92, 64],
            [66, 71, 83, 99],
            [1, 6, 10, 55],
        ],
        dtype=torch.float32,
    )
    if not with_ink:
        boxes.zero_()
    labels = torch.zeros(6, 4, 4)
    labels[:, 2] = boxes
    old, oldparts = previous(xyz, boxes)
    new, newparts = objective(xyz, labels)
    torch.testing.assert_close(old, new, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(oldparts, newparts[:4], rtol=2e-6, atol=1e-6)
    assert newparts[-1] == 0
    for a, b in zip(torch.autograd.grad(old, xyz), torch.autograd.grad(new, xyz), strict=True):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=2e-6)


def test_equal_weight_independent_of_object_width():
    labels = torch.tensor([[[3, 1, 4, 2], [10, 1, 44, 27], [44, 2, 60, 21], [60, 4, 61, 9]]])
    assert owned_sites(labels[0].tolist())
    m, d, w, n, v = grid_labels(labels, 9, 17)
    assert n[0, 0] == 1 and n[0, 1] > 20 and (n != 0).all() and v.all()
    assert w[0, 0, 0] == 1 and torch.isclose(w.sum(), torch.tensor(4.0))
    reorder = grid_labels(labels.flip(1), 9, 17)
    for a, b in zip((m, d, w), reorder[:3], strict=True):
        assert torch.equal(a, b)
