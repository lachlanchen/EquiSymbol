import numpy as np
import torch
import pytest
from PIL import Image
from research.train_stream_one_sign import Sheets, cycles, validation, Single, HALF
from research.assemble_stream_one_sign import joint


def planes():
    t = torch.zeros((34, 48, 48), dtype=torch.uint8)
    t[:, :28, 12:20] = 255
    t[:, 18:36, 32:44] = 255
    return t


def test_construction():
    batch = Sheets(planes())
    g = torch.Generator().manual_seed(77)
    a, b = next(cycles(torch.arange(34), g))
    z, q, y = batch(a, b, g)
    assert z.shape == (68, 48, 48) and q.shape == (68,)
    assert y[:34].min() == 1 and not y[34:].any()
    assert z.min() == 0 and z.max() == 255 and z.flatten(1).amax(1).min() > 0
    assert (z[:34] != z[34:]).flatten(1).any(dim=1).all()
    assert q.isfinite().all()
    with pytest.raises(ValueError):
        batch(a, b[:3], g)


def test_all_visits_and_terminal_odd_group():
    n = HALF * 3 + 1
    pairs = list(cycles(torch.arange(n), torch.Generator().manual_seed(1221)))
    keys = torch.cat([a for a, b in pairs])
    other = torch.cat([b for a, b in pairs])
    assert (keys != other).all()
    for val in (keys, other):
        assert torch.equal(val.sort().values, torch.arange(n))
    assert len(pairs[-1][0]) == 1
    with pytest.raises(ValueError):
        next(cycles(torch.arange(1), torch.Generator()))


def test_epoch_independent_calibration():
    torch.manual_seed(4411)
    model = Single()
    bank = Sheets(planes())
    a, b = [
        validation(model, bank, torch.arange(34), torch.Generator().manual_seed(31)) for _ in range(2)
    ]
    assert np.array_equal(a, b) and np.all((a >= 0) & (a <= 1))
    assert a.shape == (2, 34)


def test_pair_placements_preserve_outer_ink():
    a = Image.new("RGBA", (11, 15), (50, 0, 0, 0))
    b = Image.new("RGBA", (16, 12), (111, 80, 33, 121))
    x = joint(a, b)
    y = joint(a, b, True)
    assert x.size == (27, 15) and y.size == (16, 27)
    assert x.crop((0, 0, 11, 15)).tobytes() == a.tobytes()
    assert y.crop((0, 15, 16, 27)).tobytes() == b.tobytes()
