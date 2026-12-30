"""Only synthetic strips. No original image or fitted model."""

import numpy as np
import pytest

from equisymbol.scan import Sheet
from equisymbol import scan_plane as p
from . import probes as b, emit, grade


def sheet(text="X:2A 3"):
    n = len(text)
    im = np.arange(8 * 7 * n, dtype=np.uint8).reshape(8, 7 * n)
    box = np.array([[7 * i, 0, 7 * (i + 1), 8] for i in range(n)])
    keys = np.array([p.NAMES.index(c) + 1 for c in text])
    field = p.Document(keys, np.zeros((n, p.DIM), np.int8), box, np.arange(n))
    return Sheet(im, None, field)


def answer(src, i, j):
    return dict(
        camera="scan", status="ok", stop="interval", start=i, end=j, **src.slice(i, j)
    )


def test_address():
    s = sheet()
    why, plan = b.choices(s, answer(s, 1, 4))
    assert why == "eligible" and len(plan) == 6
    assert plan["own"].site == 2 and plan["outside_own"].site == 0
    assert plan["own"].ink.rgba == p.glyph(s.ink, s.page.locations[2]).rgba
    assert (
        b.successor("9") == "0" and b.successor("Z") == "A" and b.successor("z") == "a"
    )
    assert b.choices(s, answer(s, 1, 2)) == ("no_alphanumeric", {})
    assert b.arms(s.page.keys, lambda _: p.atlas()[3], 0, 3) == ("already_named", {})
    assert len(b.choices(s, answer(s, 0, len(s)))[1]) == 3


def test_move_tie():
    s = sheet("a7o")
    a = answer(s, 1, 2)
    assert b.choices(s, a)[1]["outside_own"].site == 0


def test_check_all_subranges(tmp_path):
    s = sheet()
    _, plan = b.choices(s, answer(s, 1, 4))
    archive = tmp_path / "archive.zip"
    with emit.d.witness.Store(archive, True) as log:
        draws = []
        for k, ch in plan.items():
            changed = s.change(ch.site, ch.ink)
            for i in range(len(s)):
                for j in range(i + 1, len(s) + 1):
                    reply = b.serial(answer(changed, i, j), log, emit.d.witness)
                    b.sealed(reply, ch, s, log, emit.d.witness)
                    draws.append((reply, k))
        assert len(draws) == 126
    with emit.d.witness.Store(archive) as log:
        for result, k in draws:
            b.sealed(result, plan[k], s, log, emit.d.witness)
    with pytest.raises(AssertionError):
        with emit.d.witness.Store(archive) as log:
            b.sealed(draws[3][0] | dict(text=""), plan["same"], s, log, emit.d.witness)


def test_changes():
    s = sheet()
    old = answer(s, 1, 4)
    for k, c in b.choices(s, old)[1].items():
        new = answer(s.change(c.site, c.ink), 1, 4)
        r = grade.change(old, new, c.site)
        assert r["identical"] and r["included"] == (not k.startswith("outside"))
        assert r["hole"] == (k in ("own", "foreign"))
    r = grade.change(old, dict(status="unavailable"), 1)
    assert not any(r.values())


def test_intervals():
    def items(n):
        return [
            dict(
                stratum="eligible",
                document=i,
                prior=1,
                identical_crops=None,
                checks={
                    k: dict(
                        completed=True,
                        identical=True,
                        included=True,
                        hole=k == "own",
                        unchanged=k == "same",
                    )
                    for k in ("own", "same", "next")
                },
            )
            for i in range(n)
        ]

    assert not grade.summary(items(127))["passes"]
    x = grade.summary(items(128))
    assert x["passes"] and x["inside"]["contrasts"]["own_minus_same"]["interval"] == [
        0,
        0,
    ]
    assert not x["matched"]["n"] and x["earlier"]["prior_miss"]["n"] == 0


def test_distinct_crops_same_codes(tmp_path):
    s = sheet()
    old = answer(s, 1, 4)
    flags, updates = {}, {}
    with emit.d.witness.Store(tmp_path / "marks.zip", True) as log:
        for k, c in b.choices(s, old)[1].items():
            y = answer(s.change(c.site, c.ink), 1, 4)
            flags[k] = grade.change(old, y, c.site)
            updates[k] = dict(answer=b.serial(y, log, emit.d.witness))
    observation = grade.obstruction(flags, updates, False)
    assert observation == dict(preserved=True, anywhere=True, common=True)
    assert grade.losses([dict(pressure=observation)])["bound"] == 0.5
    assert flags["own"]["hole"] and flags["foreign"]["hole"]
