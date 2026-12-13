from types import SimpleNamespace
import numpy as np
import pytest
import torch

from radial import stream_pointer_vision as v
from radial.stream_folio import Glyph, Folio


def test_visually_equal_and_spelled_equal_kept_separate():
    q = Glyph(1, 1, bytes.fromhex("234567ff"), text="B")
    p = Glyph(1, 1, q.rgba, text="C")
    r = Glyph(1, 1, bytes.fromhex("234568ff"), text="B")
    keys = v.identities(Folio((q,)), Folio((p, r)))
    assert keys.tolist() == [1, 1, 2]
    a = np.array([(0, 0.7, 0.2), (1, 0.9, 0.05), (0, 0.95, 0.03)], dtype=v.INDEX)
    text = v.spell("𐆐本", a)
    assert text == "𐆐本𐆐"
    f = v.local(keys, a, text, 1)
    assert f.shape == (3, 48)
    assert f[:, 28].tolist() == [255, 255, 0]
    assert f[:, 38].tolist() == [255, 0, 255]


@pytest.mark.parametrize("n", [1, 3, 10, 20])
def test_all_lengths(n):
    x = np.arange(n) % 4
    y = np.arange(34) % 6
    y[7 : 7 + n] = x
    out = v.pairs(np.r_[x, y], n)
    for a, b, fields in [(x, y, out[:n]), (y, x, out[n:])]:
        for j, k in enumerate(v.MATCHES):
            for i in range(len(a)):
                for d in range(2):
                    left = i if not d else i - k + 1
                    yes = 0 <= left <= len(a) - k and any(
                        np.array_equal(a[left : left + k], b[t : t + k]) for t in range(len(b) - k + 1)
                    )
                    assert int(fields[i, j * 2 + d]) == yes


def test_full_coverage_and_new_context():
    def layer(x, bank, keep):
        return (x[:, :, :3] @ bank.T).cumsum(1)

    obj = SimpleNamespace(device=torch.device("cpu"), layer=layer, bank=torch.eye(3))
    table = torch.zeros(3, 384)
    table[1, 0] = 1
    table[2, 2] = 1
    keys = np.array([1] * 100 + [2] * 193)
    out = v.estimate(obj, table, keys, [100, 193])
    assert out["value"].tolist() == [0] * 100 + [2] * 193
    assert out[0][1] == out[100][1] == out[-1][1]
