"""No source assets. Test the geometric convention and masked optimization."""

import math
import numpy as np
import torch
from research import train_stream_manuscript_detector as m
from research import train_stream_letterpress as older


def test_draw_and_targets_agree_with_one_pixel_offset():
    transforms = torch.tensor([[[1.0, 0, 3], [0, 1.0, -1]], [[1.0, 0, 0], [0, 1.0, 0]]])
    rect = torch.tensor([[[46.5, 58.5, 1, 1]], [[46.5, 58.5, 1, 1]]])
    blobs = torch.zeros((2, m.N, m.N))
    blobs[:, 58, 46] = 1
    moved = m.push(rect, transforms)
    inverse = transforms.clone()
    inverse[:, :, 2] *= -1
    field = m.pull(blobs, inverse, m.square("cpu"))
    for j in range(2):
        u, v, w, h = moved[j, 0].tolist()
        assert w == h == 1
        assert math.isclose(float(field[j, 0, int(v), int(u)]), 1.0, abs_tol=1e-5)
        assert torch.nonzero(field[j, 0] > 0.5).tolist() == [[int(v), int(u)]]


def test_rects_are_hulls_for_shear_rotation_and_padding():
    src = torch.tensor([[[10.0, 10.0, 12.0, 4.0], [0, 0, 0, 0]]])
    transform = torch.tensor([[[0.0, 2.0, 6.0], [-3.0, -0.5, 50.0]]])
    corners = torch.tensor([[4.0, 8.0, 1.0], [4.0, 12.0, 1.0], [16.0, 8.0, 1.0], [16.0, 12.0, 1.0]])
    dst = corners @ transform[0].T
    a, b = dst.amin(0), dst.amax(0)
    answer = m.push(src, transform)[0]
    assert torch.equal(answer[0], torch.cat(((a + b) / 2, b - a)))
    assert answer[1, 2:].sum() == 0


def test_lattice_matches_original_sparse_and_dense():
    axis = (torch.arange(m.GRID) + 0.5) * m.STEP
    t = torch.Generator().manual_seed(133)
    b = torch.rand((3, 48, 4), generator=t)
    b[:, :, :2] = b[:, :, :2] * 192 - 16
    b[:, :, 2:] = b[:, :, 2:] * 45 + 11
    b[1, 1:] = 0
    b[2] = 0
    out = m.target(b, axis)
    assert out.shape == (3, 5, 40, 40)
    for p, q in zip(b, out, strict=True):
        label = older.labels(p[p[:, 2] > 0].numpy())
        np.testing.assert_allclose(q.numpy(), label, rtol=1e-6, atol=2.0e-6)
    assert out[-1].count_nonzero() == 0


def test_supervision_retains_near_edge_letter_but_masks_incomplete_context():
    count = m.REAL + m.SIMULATED
    region = torch.tensor([[[14.0, 26.0, 28.0, 25.0]]]).expand(count, -1, -1)
    y = m.target(region, (torch.arange(m.GRID) + 0.5) * m.STEP)
    x = torch.zeros_like(y, requires_grad=True)
    ob = m.objective(x, y, m.window(count, x.device))
    (d,) = torch.autograd.grad(ob, x)
    assert d[: m.REAL, :, :, :4].count_nonzero() == 0
    assert d[: m.REAL, 1:, 6, 4].abs().sum() > 0
    assert d[m.REAL :, 0, :, 0].abs().sum() > 0


def test_synthetic_loss_and_gradient_unchanged():
    t = torch.Generator().manual_seed(4876)
    x = torch.randn((4, 5, 40, 40), generator=t, requires_grad=True)
    z = torch.rand((4, 5, 40, 40), generator=t)
    z[:, 0, :23] = 0.0
    before = older.objective(torch.nn.Identity(), x, z)
    after = m.objective(x, z, m.window(len(x), x.device))
    torch.testing.assert_close(before, after, rtol=1.0e-6, atol=1.0e-6)
    (a,) = torch.autograd.grad(before, x)
    (b,) = torch.autograd.grad(after, x)
    torch.testing.assert_close(a, b, rtol=1.0e-6, atol=1.0e-6)


def test_schedule_endpoints():
    assert math.isclose(m.rate(128), 4.0e-4)
    assert math.isclose(m.rate(m.STEPS), 2.0e-5)
    assert m.rate(1) > 0.0
    assert m.AT == (3072, 6144)
