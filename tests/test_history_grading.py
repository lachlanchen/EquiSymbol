"""Prove the grouping and promotion logic on an independent fixture."""

import json
import numpy as np
import pytest
from research.book_history import check, score, turns, emit


def test_one_half_and_order():
    a = [1, 1, 11, 11]
    for b in [
        [1, 1, 11, 11],
        [1, 1, 6, 11],
        [1, 1, 5, 11],
        [1, 1, 20, 11],
        [1, 1, 21, 11],
        [1, 1, 22, 11],
        [11, 11, 25, 25],
    ]:
        assert check.compatible(a, b) == (score.intersection(a, b) >= 0.5)
    assert check.compatible(a, [1, 1, 6, 11])
    assert not check.compatible(a, [1, 1, 5, 11])


def dataset():
    subjects = [
        dict(ordinal=i, book="fixture", eligible=True, head=chr(0x6800 + i))
        for i in range(48)
    ]
    rows = []
    for q in turns.schedule(subjects):
        got = dict(q)
        got["twin_id"] = q["pair"]
        got["observed"] = dict(
            status="ready", geometry=True, captions=True, caption_cells=3, expected=3
        )
        if q["kind"] == "direct" and q["print"] == "standard":
            got["generic"] = dict(right=False, top5=False, rejected=False)
        for arm in emit.STAGES:
            pos = q["kind"] != "pair" or arm == "pair"
            got[arm] = dict(nominated=True, pointer=pos)
            for direction in check.MODES:
                got[arm][direction] = dict(
                    issued=pos,
                    top5=pos,
                    page=pos,
                    complete=pos,
                    caption=pos,
                    chosen=None,
                    next_address=False,
                    status="ready" if pos else "no_column",
                )
        rows.append(got)
    return rows


def test_strict_cluster_and_direct_gates():
    rows = dataset()
    whole = score.report(rows)
    assert score.decision({"fixture": whole})["course"] == "pair"
    role = whole["scores"]["own_all"]["paired"]
    assert role["single"]["passed"] and role["single"]["interval"] == [1.0, 1.0]
    assert role["scores"]["pair"]["total"] == 48
    json.dumps(whole, allow_nan=False)
    for r in rows:
        if (
            r["kind"] == "pair"
            and r["language"] == "zh"
            and r["print"] == "camera"
            and r["target"] % 2 == 0
        ):
            r["pair"]["own_all"]["complete"] = False
    review = score.report(rows)
    assert score.decision({"fixture": review})["course"] == "single"
    assert review["scores"]["own_all"]["paired"]["scores"]["pair"]["total"] == 24
    for r in rows:
        if r["language"] == "glyph" and r["print"] == "camera":
            for arm in emit.STAGES:
                r[arm]["own_all"]["complete"] = False
    assert score.decision({"fixture": score.report(rows)})["experimental_only"]
    with pytest.raises(AssertionError):
        score.paired_table(rows[:-1], "own_all")


def test_exact_losses():
    mat = np.zeros((24, 2, 3), np.int32)
    mat[:4, :, 0] = 1
    mat[4:9, :, 2] = 1
    result = score.contrast(mat)
    assert result["parent"]["gain"] == 10 and result["parent"]["loss"] == 8
    assert not result["parent"]["passed"]
