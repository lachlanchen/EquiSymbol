"""No training, external images or known target strings."""

import numpy as np
import pytest
import torch

from research import emit_stream_writing as predict
from research import grade_stream_writing as grade
from research import select_stream_packed as packed
from research import select_stream_writing as base


def test_first_label_wins_ties_even_at_fifth_boundary():
    x = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [1.0, 8.0, 1.0, 7.0, 9.0, 3.0, 1.0],
        ]
    )
    assert predict.ids(x).tolist() == [[0, 1, 2, 3, 4], [6, 5, 4, 3, 2], [4, 1, 3, 5, 0]]


def test_readout_requires_exact_provenance_and_acceptance():
    x = {"shape": "q", "normalized": "q"}
    blank = {"shape": None, "normalized": "vacant"}
    proposal = ([4, 2, 1, 11, 15], [0.8, 0.1, 0.03, 0.01, 0.01], 0.4, 0, 0.5)
    rows = [predict.shorten(proposal, x, 0.4, 0), predict.shorten(proposal, blank, 0.4, 1)]
    assert predict.verify([x, blank], rows, 0.4) == 2
    assert grade.matches(rows[0], 4)["correct"]
    assert grade.matches(rows[0], 11)["top5"]
    assert not any(grade.matches(rows[1], -1).values())
    for field, value in (
        ("code", "damaged"),
        ("confidence", 0.8),
        ("accepted", False),
        ("style", predict.GROUP),
        ("top", [4, 2, 1, 2, 15]),
    ):
        with pytest.raises(AssertionError):
            predict.verify([x, blank], [rows[0] | {field: value}, rows[1]], 0.4)
    with pytest.raises(ValueError):
        predict.verify([x], rows, 0.4)
    multiple = predict.shorten(proposal[:3] + (predict.GROUP, 0.5), x, 0.4, 0)
    assert not multiple["accepted"]
    assert predict.verify([x], [multiple], 0.4) == 1


def selector_record(loss=0, groups=0, threshold=0.8):
    return dict(
        records={k: dict(full_hits=n // 2 - loss) for k, n in base.SIZES.items()},
        group_size=1024,
        false_singles=groups,
        threshold=threshold,
        mean=0.5,
    )


def test_gate_checked_per_dataset_and_against_both_controls():
    same = {k: selector_record() for k in base.ROUTES}
    assert base.choose(same)["selected"] == "parent"
    v = selector_record()
    edge = min(base.SIZES.values()) * 15 // 1000

    def evaluate(sample, dense=v, ratio=10):
        return packed.accept(v, dict(dense=dense, refit=sample), dict(table_ratio=ratio))

    assert evaluate(selector_record(edge, 20))["optional"]
    assert not evaluate(selector_record(edge + 1))["optional"]
    assert not evaluate(selector_record(edge), selector_record(-1))["optional"]
    assert not evaluate(selector_record(groups=21))["optional"]
    assert not evaluate(selector_record(threshold=None))["optional"]
    assert not evaluate(v, ratio=9.999999999999)["optional"]
    assert not evaluate(v)["automatic"]


def test_signs_and_unequal_cluster_sizes():
    rows = []
    for i, (label, writer) in enumerate([("X", "A"), ("Y", "A"), ("X", "B")]):
        row = dict(
            label=label, writer=writer, values={m: dict(hit=False, exchange=False) for m in predict.ALL}
        )
        for k in (("faces", "vision"), ("faces",), ("repeat",))[i]:
            row["values"][k]["hit"] = True
        rows.append(row)
    out, d = grade.differences(rows, "faces")
    assert out["faces_repeat"] == dict(delta=1 / 3, wins=2, losses=1)
    assert out["vision_faces"] == dict(delta=-1 / 3, wins=0, losses=1)
    assert out["selected_parent"] == out["selected_exchange"]
    # Two A clusters give +1, two B clusters give -1. Two X clusters give zero.
    assert np.array_equal(grade.intervals(rows, d, "writer")[0], [-1, 1])
    assert np.array_equal(grade.intervals(rows, d, "label")[0], [0, 1])
    test = grade.comparisons(rows, "faces", "stust")
    assert [b["n"] for b in test["by_id"]] == [2, 1]
    assert not grade.gate(test["contrasts"])["added"]


def test_strict_lower_limits():
    k = ("faces_repeat", "vision_faces", "selected_parent", "refit_selected", "refit_dense")
    values = {name: {"writer": [1e-10, 0.1], "label": [1e-10, 0.1]} for name in k}
    assert all(grade.gate(values).values())
    values["faces_repeat"]["label"][0] = 0.0
    values["vision_faces"]["writer"][0] = 0.0
    values["refit_dense"]["writer"][0] = -0.015
    assert grade.gate(values) == dict(added=False, knowledge=False, retention=False, selected=True)


def test_independent_count_matches_on_synthetic_records():
    from research import recount_stream_writing as replay

    n = 33
    rng = np.random.default_rng(171)
    best = rng.integers(0, 11, size=(n, 7))
    truth = rng.integers(0, 11, size=(n, 1))
    exchange = np.roll(best, 1, axis=0) == truth
    hit = best == truth
    mask = rng.random(size=(n, 7)) < 0.7
    values = dict(hit=hit, exchange=exchange, accepted=mask, top5=hit, correct=hit & mask)
    rows = []
    for i in range(n):
        rows.append(
            dict(
                i=i,
                label=str(truth[i, 0]),
                code=int(truth[i, 0]),
                clean=True,
                writer=str(i % 6),
                corpus="stust",
                qualified=True,
                reason="keep",
                empty=False,
                old=False,
                drawings=False,
                calibration=False,
                values={
                    name: {k: bool(y[i, j]) for k, y in values.items()}
                    for j, name in enumerate(replay.MODELS)
                },
            )
        )
    stat = grade.comparisons(rows, "faces", "stust")
    scores = grade.reports(rows)
    full = dict(**stat, all=scores, clean=scores, decision=grade.gate(stat["contrasts"]))
    check = replay.cohort("stust", full, rows, best, values, "faces")
    assert check["n"] == n and check["intervals"] == 24
    full["by_id"][0]["hits"]["parent"] += 1
    with pytest.raises(AssertionError):
        replay.cohort("stust", full, rows, best, values, "faces")
