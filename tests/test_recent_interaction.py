from itertools import product

import numpy as np
import pytest
import torch

from equisymbol.visual_dialogue import question_contrast as paths, ink_writer, surface
from research.recent_reading import interaction as i, verify_interaction as v
from test_diagram_coupling_memory import plane, request, small


def test_exact_order():
    xs = [0.0, -0.0, 2**-149, -(2**-149), 2**62, -(2**62), 20.125]
    items = list(product(xs, [0, 12, surface.STOPS[-1]]))
    assert sorted(items, key=lambda t: i.word(*t)) == sorted(
        items, key=lambda t: (t[0], -t[1])
    )
    for s in [1 / 3, float("inf"), 1e-100]:
        with pytest.raises(ValueError):
            i.word(s, 1)


def test_worst_margin():
    # Eighty-one distinct preferences, including 4-way tie in unperturbed scores.
    for values in product([-1, 0, 1], repeat=4):
        rows = []
        for j, score in enumerate(values):
            k = i.word(float(score), 3) - i.word(0.0, 8)
            rows.append(
                dict(
                    rank=str(k),
                    x=3,
                    y=8,
                    prefer=(k > 0) == (j in (0, 3)),
                    leaf=False,
                    branch=False,
                    exact=False,
                    reached=True,
                    t=0,
                    tie=score == 0,
                )
            )
        got = v.reduce(rows)
        margin = (values[0] - values[1] - values[2] + values[3]) / 4
        assert got["unperturbed"] == margin and got["attainable"] == (margin > 0)
        assert got["minimum"] <= got["centred"]


def test_subtree_and_spurious_competitor():
    p = paths.Fork(0, 0, (151643, 8, 7), (90, 11))
    row = np.zeros(surface.SIZE, dtype="<f4")
    row[151644] = 100
    row[151643] = row[7] = row[8] = row[90] = row[11] = 99
    a = i.compare(row, p)
    assert a == v.facts(row, p)
    assert a["tie"] and a["g"] == a["x"] == 7 and a["y"] == 11
    row[0] = 99
    assert i.compare(row, p) == v.facts(row, p) and i.compare(row, p)["g"] == 0
    row[9] = np.nan
    with pytest.raises(ArithmeticError):
        i.compare(row, p)


@pytest.mark.parametrize("pictured", [True, False])
def test_logged_greedy_prefix(pictured):
    torch.manual_seed(2601)
    model = small()
    r = request(plane(4), None) if pictured else i.prompt.Prompt((1, 7, 8, 5), ())
    scores = []
    (raw,) = ink_writer.write(
        model, [r], limit=3, inspect=lambda t, w: scores.append(w[0].clone())
    )
    assert len(raw.feedback) == 3
    for t in range(3):
        row, winner = i.clamped(model, r, None, raw.feedback[:t])
        assert np.array_equal(row, scores[t].numpy()) and winner == raw.feedback[t]
    altered = ((raw.feedback[0] + 9) % surface.CONTENT,)
    second, _ = i.clamped(model, r, None, altered)
    assert not np.array_equal(second, scores[1].numpy())
