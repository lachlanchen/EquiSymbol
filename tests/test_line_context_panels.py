"""Small constructed counts to test the distinction between use and evidence."""

import pytest
from research.line_context import compare as c, fits
from research.line_context import reprint


def group(n, ming=False):
    return dict(
        summary=dict(
            n=n,
            methods={
                m: dict(working=dict(title=109 if m == "predict" and ming else n - 20, record=n - 36))
                for m in c.METHODS
            },
        ),
        paired={a + "-" + b: dict(gain=50, loss=1, bounds=[0.01, 0.1]) for a, b in c.CONTRASTS},
    )


def fixture():
    screen = {k: group(512) for k in ("a", "b", "c", "d")}

    def browser(alt):
        return {
            f"test_{language}_{s}": group(256, not alt and language == "en" and s == "ming")
            for language in ("en", "zh")
            for s in ("ming", "regular")
        }

    new = browser(True)
    new.update(test_en=group(512), test_zh=group(512))
    prose = dict(
        visible_size=10000, methods={m: dict(working=dict(compact_errors=98)) for m in c.METHODS}
    )
    return screen, browser(False), new, prose


def test_policy():
    old, b, s, p = fixture()
    assert c.gate(old, b, s, p)["eligible"] == "context"
    s["test_en"]["paired"]["context-rotate"]["bounds"][0] = 0
    r = c.gate(old, b, s, p)
    assert not r["effects"]["occurrence"] and r["eligible"] == "context"
    p["methods"]["context"]["working"]["compact_errors"] += 30
    assert c.gate(old, b, s, p)["eligible"] == "context"
    p["methods"]["context"]["working"]["compact_errors"] += 1
    assert c.gate(old, b, s, p)["eligible"] == "print"
    for d in c.PREFERENCE:
        b["test_en_ming"]["summary"]["methods"][d]["working"]["title"] = 191
    assert c.gate(old, b, s, p)["eligible"] is None


def test_family_weights():
    v = []
    for i in range(4):
        for f in (0, 1):
            v.append(
                dict(
                    index=len(v),
                    unit=i,
                    answers={
                        "print": {"working": {"title": f == 0}},
                        "repeat": {"working": {"title": False}},
                    },
                )
            )
    assert c.pairs(v, "print", "repeat", "title")["bounds"] == [0.5, 0.5]
    with pytest.raises(AssertionError):
        c.pairs(v[:-1], "print", "repeat", "title")


def test_paths():
    assert fits.files("print")[0] != reprint.NOTE and fits.files("repeat")[0].parent == reprint.PUBLIC
    assert sum(sum(c.collect.expected(k).values()) for k in c.METHODS) == 31168
