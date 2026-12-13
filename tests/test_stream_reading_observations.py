"""Small physical fixtures for the two-camera contract."""

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate

from radial.stream_visual_slots import processor_plane
from research.observe_stream_reading_layer import lookup, contacts, alter


def test_teacher_cell_order():
    ink = torch.randint(
        0, 256, (128, 48, 48), generator=torch.Generator().manual_seed(37), dtype=torch.uint8
    )
    p, g = contacts(ink)
    small = 255 - interpolate(ink.float().view(-1, 1, 48, 48), 32, mode="area").round().byte()
    images = [
        Image.fromarray(sheet.numpy())
        for sheet in small.view(2, 8, 8, 32, 32).permute(0, 1, 3, 2, 4).reshape(-1, 256, 256)
    ]
    raw, grid = processor_plane(images)
    torch.testing.assert_close(p, raw, rtol=0, atol=0)
    torch.testing.assert_close(g, grid)


def test_bank_indices_are_face_local():
    labels = [torch.tensor(v) for v in ([0, 1], [0], [0, 1, 2], [3])]
    resolved = lookup(labels, 4)
    assert resolved.tolist() == [[0, 1, 5, 6], [2, 4, 5, 6], [3, 4, 5, 6], [0, 1, 5, 6]]


def test_physical_views_repeat_from_seed():
    a = np.random.default_rng(1299).integers(0, 256, (3, 2, 48, 48), dtype=np.uint8)
    saved = a.copy()
    stack = []
    for _ in range(2):
        gen = torch.Generator().manual_seed(127)
        stack.append([alter(a, i, "cpu", gen) for i in range(4)])
    assert np.array_equal(saved, a)
    assert np.array_equal(stack[0], stack[1]) and np.array_equal(a, stack[1][0])
    assert len({k.tobytes() for k in stack[0]}) == 4
