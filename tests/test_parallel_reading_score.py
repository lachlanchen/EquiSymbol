import numpy as np
import pytest

from research.parallel_reading import analysis as a, score, closure


def out(text, *, status="close"):
    return dict(text=text, valid=True, visible="raw", stop=status)


def test_require_option_and_spelling():
    options = {"A": "North wind", "B": "snow"}

    def get(x, form="extended", stop="close"):
        return a.rate(out(x, status=stop), "A", form, options)

    assert get(" ａ.  North  wind \t")["exact"]
    r = get("B. snow")
    assert r["format"] and not r["exact"]
    assert (
        get("A. North wind", "short")["loose"]
        and not get("A. North wind", "short")["exact"]
    )
    assert not get("A. North Wind")["exact"]
    assert not get("A", "short", "cap")["loose"]
    assert not get("Any old text")["loose"]
    assert not get("A. snow")["format"]
    assert get("a", "short")["exact"]


def test_numeric_format_and_cap():
    assert a.rate(out(" -２,０００.０ "), "-2000", "short")["exact"]
    assert not a.rate(out("0.3333333333333333"), "0.33333333333333331", "short")[
        "exact"
    ]
    assert a.rate(out("1×6\n6"), "6.00", "extended")["exact"]
    assert not a.rate(out("1×6\n6"), "6.00", "short")["exact"]
    assert not a.rate(out("3\n6"), "6.00", "extended")["format"]
    assert not a.rate(out("3 × 2=6元"), "6.00", "extended")["exact"]
    assert a.rate(out("3 × 2=6元"), "6.00", "extended")["loose"]
    assert not a.rate(out("1,20"), "120", "short")["format"]
    assert not a.rate(out("7", status="cap"), 7, "short")["exact"]
    assert not a.rate(out("7"), "x", "short")["gradable"]
    assert a.rate(None, "2", "short")["stop"] == "missing"
    assert not a.rate(out("6"), "6", "extended")["exact"]


def test_require_all_and_cluster_questions(monkeypatch):
    monkeypatch.setattr(a, "REPEATS", 251)
    seq = []
    for i in range(12):
        grades = {}
        for name in a.ARMS:
            grades[name] = {
                r: a.rate(
                    out("6"),
                    "6" if name == "fork" and (i < 6 or j != 0) else "9",
                    "short",
                )
                for j, r in enumerate(a.ROUTES)
            }
        seq.append(dict(part="noise", family=i // 6, scores=grades))
    s = a.summarize(seq)
    assert s["joint"]["fork"]["exact"] == 6
    assert s["families"] == s["paired"]["fork-predict"]["n"] == 2
    assert s["paired"]["fork-predict"]["ci95"] == [0, 1]
    assert a.interval(np.ones(7))["ci95"] == [1, 1]


def test_retention_blocks_replacement():
    parts = {}
    for name in ("book", "math"):
        parts[name] = {
            "all": dict(
                n=10,
                joint={k: dict(exact=8) for k in a.ARMS},
                paired={
                    k: dict(ci95=[0.1, 0.3])
                    for k in ["regular-predict", "fork-predict", "fork-regular"]
                },
            )
        }
    checks = dict(regular=dict(passed=True), fork=dict(passed=True))

    def choose():
        return score.decision({"collections": parts}, checks)["choice"]

    assert choose() == "regular"
    parts["book"]["all"]["paired"]["regular-predict"]["ci95"][0] = 0
    assert choose() == "fork"
    checks["fork"]["passed"] = False
    assert choose() == "predict"
    with pytest.raises(ValueError):
        closure.closed(None)
