"""Closed synthetic exercises for reporting, without any model or label file."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest
import torch

from radial.stream_deictic import Reader
from research import grade_stream_referents as analysis
from research.emit_stream_deictic import record_logits, save_plane, plane, methods
from research.diagnose_stream_referents import limits


def test_complete_logits():
    n = 11
    net = Reader()
    a = torch.randn(1, n, 512)
    m = torch.tensor([n])
    vals, raw = record_logits(net, lambda: net(a, m, m).argmax())
    assert int(vals) == int(raw.argmax()) and not net._forward_hooks
    f = save_plane(raw)
    assert np.array_equal(plane(f), raw.numpy())
    with pytest.raises(ValueError):
        plane(dict(f, n=n + 1))
    with pytest.raises(RuntimeError):
        record_logits(net, lambda: (_ for _ in ()).throw(RuntimeError()))
    assert not net._forward_hooks


def test_contrast_shifts():
    n = 0
    for values in product(range(-3, 4), repeat=4):
        a, b, c, d = map(Fraction, values)
        m = limits((a, b, c, d))

        def worst(t):
            return min(a + t, -(b + t), c + t, -(d + t))

        grid = [(worst(Fraction(i, 2)), i / 2) for i in range(-10, 11)]
        assert max(grid) == (m["radius"] * 2, m["bias"])
        assert m["one_offset"] == any(v > 0 for v, t in grid)
        assert m["uncentered"] == (worst(0) > 0)
        n += m["no_shared_offset"]
    assert n > 0


def contrast_rows():
    rows = []
    for k in ("name", "ink", "replaced"):
        for z in ("zh", "en"):
            for j in range(4):
                for flip in range(2):
                    for slot in range(1 if k == "replaced" else 2):
                        values = {}
                        for arm in methods({"task": k}):
                            good = arm == "paired" or (arm == "independent" and j == 0) or slot == flip
                            row = (
                                {"single": True, "unread": True}
                                if k != "name"
                                else {
                                    "title": good,
                                    "entry": good,
                                    "returned": good,
                                    "cited": False,
                                    "name": False,
                                    "valid": True,
                                    "ended": True,
                                }
                            )
                            if arm != "spell":
                                row.update(span=good)
                            values[arm] = row
                        rows.append(
                            dict(cluster=j, slot=slot, flip=flip, item={"task": k}, lang=z, rows=values)
                        )
    return rows


def test_disjoint_comparators():
    rows = contrast_rows()
    stats = analysis.roles(rows)
    assert stats["name/en"]["four"]["span"]["total"] == {"student": 0, "independent": 1, "paired": 4}
    assert stats["name/zh"]["four"]["title"]["total"]["spell"] == 0
    assert "spell" not in stats["ink/en"]["four"]["span"]["total"]
    assert stats["ink/en"]["individual"]["span"]["rate"]["student"] == 0.5
    assert stats["average_four"]["paired_minus"]["independent"]["delta"] == 0.75
    assert stats["sixteen"]["total"]["paired"] == 4
    assert stats["replaced/en"]["both"]["span"]["rate"]["student"] == 0
    with pytest.raises(AssertionError):
        analysis.roles(rows[1:])


def test_effect_unit():
    data = {"student": [0, 0, 1, 1] * 5, "paired": [1, 1, 0, 0] * 5}
    stat = analysis.summarize(data, [j // 2 for j in range(20)])
    yy = stat["paired_minus"]["student"]
    assert stat["clusters"] == 10 and yy["gain"] == yy["loss"] == 10
    rng = np.random.Generator(np.random.PCG64(841202))
    counts = rng.integers(10, size=(10000, 10))
    assert np.array_equal(yy["interval"], np.percentile((1 - 2 * (counts % 2)).mean(1), [2.5, 97.5]))


def test_rigorous_bounds_on_small_reference_panels():
    summary = analysis.roles(contrast_rows())
    summary["average_four"]["paired_minus"]["independent"]["interval"][0] = 0
    measures = {
        z: {"original": {"main": {"paired_minus": {"spell": {"interval": [bound, 0.12]}}}}}
        for z, bound in [("en", -0.0299), ("zh", 0.0001)]
    }
    old = {
        k: {"title": {"total": {"spell": 88, "student": 92, "paired": 87}, "questions": 100}}
        for k in ("listed", "absent", "dureader", "both_origins")
    }
    old["absent"]["returned"] = {"total": {"paired": 4, "student": 2}}
    report = {"contrasts": summary, "stages": measures, "repeated": old}
    assert analysis.gate(report)["option"] and not analysis.gate(report)["training_effect"]
    assert analysis.gate(report)["default"] == "spell"
    old["both_origins"]["title"]["total"]["paired"] = 86
    assert not analysis.gate(report)["option"]
    old["both_origins"]["title"]["total"]["paired"] = 87
    measures["en"]["original"]["main"]["paired_minus"]["spell"]["interval"][0] = -0.03
    assert not analysis.gate(report)["option"]
