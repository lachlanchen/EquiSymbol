import pytest

from research.visual_dialogue import common as c, grade as g


def fake(text, stop="close"):
    return dict(
        valid=text is not None and stop in c.STOP,
        text=text,
        stop=stop,
        visible=c.digest(str(text)),
        feedback=[5],
        size=1,
    )


def test_answer():
    assert g.chrf("中 文", "中文") == 1.0
    assert g.chrf("a", "b") == 0.0
    # F2 weights missing target grams more than extra output grams.
    assert g.chrf("a", "ab") == pytest.approx(5 / 9)
    assert g.chrf("ab", "a") == pytest.approx(5 / 6)
    assert g.chrf("aba", "ab") == pytest.approx(5 * 7 / (4 * 7 + 12))
    assert g.chrf("", "x") == 0.0
    assert not g.rate(fake(" 1 2"), {"task": "book"}, ["12"])["exact"]
    assert g.rate(fake(" 1 2"), {"task": "reading"}, ["12"])["exact"]
    assert not g.rate(fake(" 学"), {"task": "reading"}, ["學"])["exact"]
    assert g.rate(fake("Ｆ １"), {"task": "science"}, ["f 1"])["exact"]
    assert not g.rate(fake(None), {"task": "reading"}, ["12"])["exact"]
    assert g.rate(fake("river", "cap"), {"task": "wmt22"}, ["river"])["score"] == 0.0


def test_unavailable(monkeypatch):
    monkeypatch.setattr(
        c, "closed", lambda path, pin: dict(arms={"untouched": "a"}, replay={})
    )
    monkeypatch.setattr(c, "consume", lambda *a: pytest.fail("read references early"))
    with pytest.raises(ValueError):
        g.open_panel("x")


def test_diagnostic_panel():
    # Real source membership, synthetic replies and synthetic labels.
    if not (c.E / "panel.json").exists():
        pytest.skip("No enrollment")
    cases = c.read(c.E / "panel.json")["cases"]
    truth = [dict(id=x["id"], answers=[str(x.get("slot", 0))]) for x in cases]
    sequences = {k: {} for k in c.ARMS}
    for x in cases:
        for arm in c.ARMS:
            for v in c.VIEWS:
                if v == "typed" and x["task"] not in ("reading", "wmt22"):
                    continue
                exact = v != "replacement" and (
                    x["task"] != "reading" or arm == "predict" or x.get("slot", 0) == 0
                )
                sequences[arm][x["id"], v] = fake(
                    str(x.get("slot", 0)) if exact else "wrong"
                )
    x = g.aggregate(list(g.evaluate(cases, sequences, truth)))
    m = x["reading"]
    assert m["families"] == 256 and m["n"] == 512
    assert m["metrics"]["answers"]["photograph"]["exact"] == 256
    assert m["metrics"]["answers"]["photograph"]["both"] == 0
    assert m["paired"]["predict-untouched/photograph"]["lower"] == 1.0
    assert g.conditions(x, "predict", "untouched")["passed"]
    assert g.conditions(x, "predict", "answers")["passed"]
    assert not g.conditions(x, "answers", "untouched")["passed"]
    x["book"]["paired"]["predict-untouched/photograph"]["lower"] = -0.05
    assert not g.conditions(x, "predict", "untouched")["passed"]
