"""Question-change pairing and missing-evidence safeguards."""

from copy import deepcopy
import pytest
from . import stats, grade, emit


def answer(slot, hit):
    return dict(
        slot=slot,
        exact=hit,
        strict=hit,
        spelling=hit,
        both_criteria=hit,
        failed=False,
        reachable=True,
        holes=0,
        sites=[slot],
        unique=True,
        eos=True,
        empty=False,
        unsupported=False,
        on_page=True,
    )


def rates(gains, predicts=True):
    def packet(arm):
        correct = bool((arm == "change" and gains) or (arm == "conditional" and not predicts))
        out = {}
        for v in ("glyph", "joint-clean", "joint-jpeg"):
            out[v] = [answer(0, True), answer(1, correct)]
            out[v + "-erased"] = [answer(i, False) for i in range(2)]
        for v in ("clean", "jpeg", "question"):
            out["qwen-" + v] = [answer(i, v != "question") for i in range(2)]
        return out

    def make(ix, k, arms):
        return dict(key=k, id=ix, overlap=False, systems={a: packet(a) for a in arms})

    old = [make(i, k, stats.CONTROLS) for i, k in enumerate(stats.r.NAMES)]
    new = [make(i, k, (stats.BASE, *stats.ARMS)) for i, k in enumerate(stats.r.NAMES)]
    with pytest.raises(ValueError):
        grade.merge_prior(deepcopy(new), old[::-1], stats.ARMS)
    return grade.merge_prior(new, old, stats.ARMS)


@pytest.mark.parametrize("gain,predicts", [(False, True), (True, False), (True, True)])
def test_recommendation(gain, predicts):
    cases = rates(gain, predicts)

    def decision():
        return stats.decide(stats.bootstrap(cases, 13), dict(reading="original"), {})

    a = decision()
    assert a["recommend"] == gain and a["predictive"] == (gain and predicts)
    assert a["reading"] == "original"
    for d in cases:
        q = d["systems"]["change"]
        q["joint-clean-erased"] = q["joint-clean"]
    assert not decision()["recommend"]


def test_controls_closed():
    assert set(emit.learning.ARMS) == {"change", "conditional", "full"}
    assert len({emit.study(k).archive for k in emit.learning.ARMS}) == 3
    with pytest.raises(ValueError):
        emit.study("grouped")
