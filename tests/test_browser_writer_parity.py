"""Negative controls for transferring a visual response into the browser."""

from base64 import b64encode
from copy import deepcopy

import pytest

from research.glyph_law.student.browser import verification as v


def event(action="draw", begin=None, end=None, x=17):
    return dict(
        action=action, begin=begin, end=end, cells=[[1, 1, b64encode(bytes([x, 48, 118, 255])).decode()]]
    )


def item():
    return v.output(
        dict(
            events=[event(), event("lift", 7, 7), dict(action="halt", begin=None, end=None, cells=[])],
            stop="eos",
        )
    )


def test_visual_identity():
    a = item()
    assert v.compare(a, item()) == dict(common=3, steps=3, received=3, exact=True, cause=None)
    b = item()
    b["stop"] = "limit"
    assert v.compare(a, b)["cause"] == "stop"
    b["events"].pop()
    diff = v.compare(a, b)
    assert diff["cause"] == "length" and diff["common"] == 2
    b = item()
    b["events"][1]["begin"] = 6
    assert v.compare(a, b)["cause"] == "begin"
    b["events"][0]["action"] = "ink"
    assert v.compare(a, b)["cause"] == "action"
    b = item()
    b["events"][1]["cells"] = v.output(dict(events=[event(x=18)], stop="eos"))["events"][0]["cells"]
    diff = v.compare(a, b)
    assert diff["cause"] == "cells" and diff["common"] == 1
    with pytest.raises(ValueError):
        v.mark(2, 1, b"1234")


def panel(flags):
    rows = []
    for i in range(32):
        a = item()
        b = item()
        if i in flags:
            b["events"][1]["end"] = 8
        rows.append(
            dict(
                index=i + 208 * (i >= 16),
                language=("en", "zh")[i % 2],
                corpus=("opus", "flores")[i // 16],
                cpu=v.compare(a, b),
                gpu=v.compare(a, item()),
                observations=dict(coarse=0, diff=2, max_abs=1e-5, count=32),
                ms=dict(total=float(i)),
                stop="eos",
                cpu_ms=7.0,
            )
        )
    return rows


def test_exact_reply_threshold():
    rows = panel((0, 1))
    facts = v.summary(rows)
    assert facts["cpu"]["shared_prefix"] == 92 and facts["gpu"]["shared_prefix"] == 96
    assert facts["groups"]["opus-en"]["cpu"]["exact"] == 7
    assert facts["groups"]["flores-zh"]["cpu"]["exact"] == 8
    assert facts["following_browser_median"]["total"] == 16
    checks = dict(
        results=dict(
            bit_exact=True,
            edit_logit_difference=0.001,
            aborted=True,
            recovered=True,
            label="unknown",
            cut=dict(count=4, route="lines"),
        ),
        original=dict(expected=4),
    )
    screens = {
        k: dict(requests=0, edited=True, calls=dict(sum=1, picture=2, passage=3)) for k in ("en", "zh")
    }
    assert v.complete_views(facts, checks, screens)
    assert not v.complete_views(v.summary(panel((0, 1, 2))), checks, screens)
    bad = deepcopy(screens)
    bad["en"]["requests"] = 1
    assert not v.complete_views(facts, checks, bad)
    checks["results"]["edit_logit_difference"] = 0
    assert not v.complete_views(facts, checks, screens)
    with pytest.raises(AssertionError):
        v.summary(rows[::-1])


def test_requires_student_seal(tmp_path, monkeypatch):
    monkeypatch.setattr(v.emit.engine, "PUBLIC", tmp_path)
    with pytest.raises(ValueError):
        v.package("a", None)
    (tmp_path / "decision.json").write_text("{}")
    with pytest.raises(ValueError):
        v.package("a", "b")
