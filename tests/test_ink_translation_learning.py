from copy import deepcopy
import numpy as np
import torch
from research.ink_translation import course as c, train as t
from equisymbol.ink_translation import model as net


def sample():
    a = np.zeros(8, c.DTYPE)
    for k in range(8):
        a[k]["clean"][:5] = [1, 4 + k, 5, 6, 2]
        a[k]["altered"][:4] = [1, 7, k + 9, 2]
        a[k]["reply"][:4] = [3, 5, k + 6, 1]
        a[k]["meta"][:] = [5, 4, 4, 2, 4, 2, 3, 1, 64500, 1234, 1, 4]
    return a


def test_do_not_teach_the_last_glyph_or_corpus_index():
    data = t.pack(sample(), "cpu")
    assert data.shape == (8, 319) and data.max().item() < 20
    source, previous, target, anchor, pairs = t.inputs(
        data, torch.tensor([5, 2, 7]), 8, 6, torch.tensor([0, 2])
    )
    assert source.tolist() == [
        [1, 7, 14, 2, 0, 0, 0, 0],
        [1, 6, 5, 6, 2, 0, 0, 0],
        [1, 7, 16, 2, 0, 0, 0, 0],
    ]
    assert anchor.tolist() == [[1, 9, 5, 6, 2, 0, 0, 0], [1, 11, 5, 6, 2, 0, 0, 0]]
    assert pairs.tolist() == [[2, 4, 2, 3]] * 2
    assert previous[0].tolist() == [0, 3, 5, 11, 1, 0]
    assert target[0].tolist() == [3, 5, 11, 1, 0, 0]


def test_same_optimizer_exposures_and_feedback():
    torch.manual_seed(15)
    table = sample()
    data = t.pack(table, "cpu")
    order, plan = c.schedule(table, limit=48)
    spec = {
        "updates": len(plan["batches"]),
        "retained": 8,
        "train": 7,
        "targets": 7 * 4 * 3,
    }
    assert plan["calibration"] == [0]
    for k in range(1, len(table)):
        positions = [
            pos
            for i, e, j, n, x, y, w in t.slices(order, plan, len(table))
            for pos in (j + w).tolist()
            if order[pos] == k
        ]
        assert len(positions) == 1
    initial = net.Writer(20, 16, d=16, h=2, depth=1, context=128)
    held = deepcopy(initial.encoder).eval().requires_grad_(False)
    out = []
    for teacher in (None, held):
        tmp = deepcopy(initial)
        torch.manual_seed(337)
        stats, curve, rows = t.learn(spec, "cpu", tmp, teacher, order, plan, data)
        check = t.validate(tmp, data, plan["calibration"])
        assert check["rows"] == 1 and check["correct"] <= 4
        assert len(curve) == 1 and len(rows) == spec["updates"]
        assert (stats["predictive"] > 0) == (teacher is not None)
        assert abs(rows[-1][-1] - 0.1) < 1e-6 and rows[0][-1] == 1.0
        out.append((rows, tmp.encoder.embed.weight.clone()))
    assert out[0][0][0][0] == out[1][0][0][0]
    assert not torch.equal(out[0][1], out[1][1])
    assert torch.equal(held.embed.weight, initial.encoder.embed.weight)
