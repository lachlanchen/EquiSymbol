"""Training-only geometric and transcription checks, no receipt files."""

import numpy as np
import torch
import torch.nn.functional as F

from equisymbol.visual_dialogue import amount_lens as m, occupancy
from research.amount_reader import teach as t, strips


def record():
    return {
        "candidates": [
            {"amount": "17,000", "geometry": [0.4, 0.6, 0.1, 0.04, -0.015]},
            {"amount": "17,000", "geometry": [0.4, 0.72, 0.1, 0.04, 0.2]},
        ],
        "values": [{"status": "absent"}] * 2
        + [
            dict(status="present", ids=[0], target="17,000"),
            dict(status="present", ids=[1], target="17,000"),
            {"status": "absent"},
        ],
    }


def test_match_nearest_and_empty():
    g, role = t.index([record()], "cpu")
    assert role.tolist() == [[3, 4]]
    p = g[:, [1, 0, 0, 1]].clone()
    p[0, 2, 1] += 0.007
    p[0, 3, 1] -= 0.24
    targets, near = t.targets(g, role, p)
    assert targets.tolist() == [[0, 0, 2, 1, 0]]
    assert near.tolist() == [[4, 3, 3, 0]]
    assert occupancy.legal(targets).all()
    x = torch.randn(1, 5, 5, requires_grad=True)
    loss = occupancy.loss(x, targets).mean()
    loss.backward()
    assert x.grad.isfinite().all()


def test_shear_preserves_projected_words():
    g, cats = t.index([record()] * 4, "cpu")
    x, y = m.axes(8 * m.ROWS, 8 * m.COLS, g.device)
    # Ramp intensity follows a pixel's original vertical coordinate.
    sheet = (y + x * 0 + 0.5).expand(4, 1, -1, -1)
    z, move = t.affine(sheet, g)
    value = F.grid_sample(z, 2 * move[:, :, :2].unsqueeze(2) - 1, align_corners=False)
    assert torch.allclose(value[:, 0, :, 0], g[..., 1], atol=4e-6)
    assert t.lighting(z).shape == z.shape
    field = torch.zeros((len(g), m.ROWS, m.COLS, 12), requires_grad=True)
    cost, detail = t.supervise(field, move, cats)
    assert torch.isfinite(detail).all()
    cost.backward()
    assert torch.isfinite(field.grad).all() and (field.grad[..., 0] < 0).sum() == 8


def test_new_strips():
    # Fixed training fonts are optional outside the training workstation.
    if not all(p.exists() for p in strips.TYPES):
        import pytest

        pytest.skip("The offline generator uses 14 local fonts")
    x, words = strips.examples(256)
    assert x.shape == (256, *m.STRIP)
    assert np.all(x.min((1, 2)) < 96)
    ids, n = strips.codes(words)
    assert all(
        "".join(m.ALPHABET[q - 1] for q in row[:k]) == v
        for row, k, v in zip(ids, n, words, strict=True)
    )
    image = strips.distort(torch.from_numpy(x[:, None]).float() / 255)
    assert image.min() >= 0 and image.max() <= 1
    assert np.array_equal(x[:3], strips.examples(3)[0])


def test_render_targets():
    image = torch.randint(0, 256, (2, 1, 64, 96), dtype=torch.uint8)
    a, b = record(), record()
    a["candidates"][1]["geometry"] = None
    x, target = strips.actual(image, [a, b])
    assert x.shape == (3, *m.STRIP) and target == ["17,000"] * 3
