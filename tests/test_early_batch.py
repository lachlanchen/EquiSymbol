from types import SimpleNamespace
import numpy as np
import pytest
from research.early_forms.seal import restore_channels, PROBES


def test_prefix_last_only_is_constrained():
    p = np.arange(24.0).reshape(3, 2, 4)
    col = np.arange(4.0)
    slot = 3 + PROBES.index("column")
    saved = np.zeros((2, 10, 4))
    saved[:, :3] = p.transpose(1, 0, 2)
    saved[:, slot] = col
    saved[0, 0, 0] += 1e-7
    reader = SimpleNamespace(observe=lambda x: (x, None, p), later=lambda x: col)
    q, d = restore_channels(reader, [1, 2], saved)
    assert np.array_equal(p, q) and d == 1e-7
    for address in [(1, 0, 0), (0, 1, 0), (0, 2, 0), (1, slot, 0)]:
        other = saved.copy()
        other[address] += 1e-7
        with pytest.raises(AssertionError):
            restore_channels(reader, [1, 2], other)
