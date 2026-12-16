"""Controls must both behave like genuine checkpoints and fail the fixed accuracy gate."""

from types import SimpleNamespace

import pytest

from research.glyph_law import continuations as loop
from research.glyph_law import continued_translation as tr, continued_retention as ret
from research.glyph_law.agreement import score as grade, recount as replay, emit


def test_study_names(tmp_path):
    for bad in [("new", "new"), (), ("shared",), ("first/last",), ("freeze",)]:
        with pytest.raises(ValueError):
            loop.Panel(tmp_path, bad, "a", (), lambda a, p: None)
    with pytest.raises(ValueError):
        emit.STUDY.declarative("exam")
    with pytest.raises(ValueError):
        emit.validate(None, {})


def test_capped_or_embedded_answers():
    seeds = (
        (" 17 ", "eos", True, "exact"),
        ("17", "cap", True, "bad_end"),
        ("17", "eos", False, "bad_end"),
        ("1117", "eos", True, "wrong_number"),
        ("117。", "eos", True, "other"),
        ("答17。", "eos", True, "contains"),
        ("十七", "eos", True, "other"),
    )
    items = []
    outputs = {a: [] for a in grade.SYSTEMS}
    for i in range(110):
        for j, lang in enumerate(("zh", "en")):
            key = str(i) + lang
            items.append(
                dict(id=key, language=lang, family=str(i), length="band", operation="-", answer="17")
            )
            for k, a in enumerate(grade.SYSTEMS):
                x, stop, ok, tag = seeds[(i + k + j * (i % 3)) % len(seeds)]
                assert replay.mark(x, "17", ok, stop)[1] == tag
                outputs[a].append(dict(uid=key, answer=dict(raw=x, stop=stop, valid=ok, hash=None)))
    sample = grade.records("new", items, outputs)
    stats = grade.summarize(sample)
    replay.compare(replay.tally(sample), stats)
    assert stats["n"] == 110 and len(stats["contrasts"]) == 6
    with pytest.raises(ValueError):
        grade.groups(sample + [sample[0]])
    sample[0]["answers"]["shared"]["outcome"] = "contains"
    with pytest.raises(AssertionError):
        replay.tally(sample)


def test_criteria_and_damaged_result():
    study = SimpleNamespace(arms=emit.STUDY.arms)
    names = tr.base.ARMS + study.arms
    data = []
    for group in ("opus", "flores"):
        for lang in ("en", "zh"):
            for k in range(10):
                y = {}
                for a in names:
                    val = 0.04 * names.index(a) + 0.2
                    cell = dict(grades=dict(ended_chrf=val, ended_wrong=0.01, ended=1))
                    y[a] = cell
                    if a != "assistant":
                        y[a + "_inverse"] = cell
                data.append(dict(corpus=group, key=str(k), direction=lang, outputs=y))
    report = tr.estimates(study, data, n=10, trials=150)
    assert tr.decision(report, "last")["passed"]
    report["groups"]["opus_en"]["arms"]["last"]["scores"]["ended"] = 8
    assert not tr.decision(report, "last")["passed"]
    hooks = {k: dict(outcomes=dict(exact=60)) for k in ("en", "zh")}
    views = {a: hooks for a in grade.SYSTEMS}
    contrasts = {a + "_minus_" + b: dict(lo=0.01) for a, b in grade.COMPARISONS}
    checks = dict(
        n=100, sums={a: dict(exact=54 if a == "last" else 56) for a in names}, criterion="exact"
    )
    required = {f"m{i}": checks for i in range(14)}
    retained = dict(statistics=required, decisions=ret.preservation(study, required, list(required)))
    report["decision"] = {a: tr.decision(report, a) for a in study.arms}
    panels = {p: dict(contrasts=contrasts, by=dict(all=views)) for p in ("old", "new")}
    result = grade.decision(panels, retained, report)
    replay.compare(replay.gate(dict(panels=panels), retained, report), result)
    assert result["alignment"] and result["practice"]
    assert result["controls"]["last"]["retention"]
    assert not result["controls"]["last"]["eligible_for_replay"]
    contrasts["last_minus_first"]["lo"] = 0
    assert not grade.decision(panels, retained, report)["alignment"]
