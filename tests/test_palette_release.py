"""No book inputs. Independent geometry, clustering, and constrained prediction."""

import numpy as np
import pytest
from research.audit_ilm_palette import assigns
from research.grade_ilm_palette import assess, change, decision, METRICS, CHANGES
from research.replay_ilm_palette import transitions, uncertainty
from research.emit_ilm_palette import FACES, MODES, PARENTS
from radial.ilm.palette import solve, Palette, project


def test_independent_contrasts():
    r = np.random.default_rng(210)
    proto = r.integers(0, 256, size=(7, 268), dtype=np.uint8)
    other = r.integers(0, 256, size=(350, 268), dtype=np.uint8)
    w, _ = solve(proto, other, np.arange(len(other)) % 7)
    p = Palette.quantize(proto, w)
    x = np.vstack((proto, other))
    a, b, c = assigns(x, p, w)
    np.testing.assert_array_equal(a, p.indices(x, "nearest"))
    np.testing.assert_array_equal(b, p.indices(x))
    np.testing.assert_array_equal(c, project(x, w))


def test_moves():
    a = {True: dict(index=[10, -2]), False: dict(index=[-2, -2])}
    b = {True: dict(index=[10, 77]), False: dict(index=[20, 4])}
    assert change(a, b) == transitions(a, b) == dict(zip(CHANGES, [0, 1, 1, 0, 1, 1, 1, 1], strict=True))


def build():
    rows = []
    for split in ["dev", "test"]:
        for page, n in enumerate((8, 4, 2)):
            for i in range(n):
                for face in FACES:
                    for reader in PARENTS:
                        marks = {}
                        for mode in MODES:
                            hit = int(mode == "align" or face == "ordinary" or i == 0)
                            marks[mode] = {k: hit for k in METRICS}
                            marks[mode]["negative"] = 1
                        rows.append(
                            dict(
                                split=split,
                                page=page,
                                id=i,
                                reader=reader,
                                face=face,
                                marks=marks,
                                changes={
                                    m: {k: int(face != "ordinary") for k in CHANGES} for m in MODES[1:]
                                },
                            )
                        )
    return assess(rows)


def test_veto_and_equal_weight():
    pages, scores, conditions = build()
    summary = scores["dev"]["fixed"]
    assert conditions["test"]["fixed"]["qualified"]
    assert summary["ordinary"]["changes"]["align"] == dict.fromkeys(CHANGES, 0)
    assert summary["serif"]["score"]["raw"]["joint"]["micro"] == 3 / 14
    assert summary["serif"]["score"]["raw"]["joint"]["mean"] == pytest.approx(
        (1 / 8 + 1 / 4 + 1 / 2) / 3
    )
    assert uncertainty(dict(panels=scores, conditions=conditions, decision="align"), pages)[1] < 1e-12
    summary["serif"]["score"]["align"]["negative"]["micro"] = 0.9
    assert decision(summary)["qualified"]
    summary["serif"]["score"]["align"]["negative"]["mean"] = 0.89
    assert not decision(summary)["qualified"]
    summary["serif"]["score"]["align"]["negative"]["mean"] = 1.0
    summary["altered"]["nearest"]["lo"] = 0.0
    assert not decision(summary)["qualified"]
    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        uncertainty(dict(panels=scores, conditions=conditions, decision="align"), pages)


def test_two_ledger_orders():
    from research.replay_ilm_palette import index_pages

    pages, _, _ = build()
    keys = index_pages(pages)
    assert keys == index_pages(pages[::-1])
    assert keys["dev", 1, "fixed", "mono"]["n"] == 4
    with pytest.raises(ValueError):
        index_pages(pages + pages[:1])
