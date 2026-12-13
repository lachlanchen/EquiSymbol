"""Audits of matched controls and isolation in the visual teacher."""

import numpy as np
import pytest
from PIL import Image
import torch
from radial.stream_visual_slots import processor_plane
from research.stream_writing_teacher import grayscale, packed
from research.stream_writing_draws import paired_indices, schedule, SOURCES, SINGLE, SHARED


def test_pristine_patch_grid_and_permutation():
    rng = torch.Generator().manual_seed(170)
    x = torch.randint(256, (5, 48, 48), dtype=torch.uint8, generator=rng)
    photos = grayscale(x)
    official, g = processor_plane([Image.fromarray(im.numpy()) for im in photos])
    assert (g == torch.tensor([1, 4, 4])).all() and g.shape == (5, 3)
    assert torch.equal(packed(photos), official)
    assert torch.equal(packed(photos.flip(0)).reshape(5, 16, -1).flip(0).flatten(0, 1), official)
    assert grayscale(torch.zeros_like(x)).min() == 255
    with pytest.raises(ValueError):
        packed(x)
    with pytest.raises(ValueError):
        grayscale(x[:0])


def test_sample_matches_old_labels():
    rng = np.random.default_rng(123)
    y = np.array([1, 0, 3, 0, 1, 1, 1, 3, 0, 5], dtype=np.int64)
    slots = np.tile([6, 7, 8], 200)
    out = paired_indices(y, 6, slots, rng)
    assert set(out) == set(range(6))
    assert np.array_equal(y[out], y[slots])
    with pytest.raises(ValueError):
        paired_indices(y, 6, np.array([9]), rng)


def test_common_columns_and_replacement():
    y = np.arange(2000) % 193
    groups = {s: np.arange(i * 256, (i + 1) * 256) for i, s in enumerate(SOURCES)}
    rep = schedule(y, groups, 41, False)
    new = schedule(y, groups, 41, True)
    assert np.array_equal(rep[:, :SHARED], new[:, :SHARED])
    assert np.array_equal(y[rep], y[new]) and np.array_equal(rep[:, SINGLE:], new[:, SINGLE:])
    assert rep.max() < 1280 and (new[:, SHARED:SINGLE] >= 1280).all()
    assert np.array_equal(new, schedule(y, groups, 41, True))
