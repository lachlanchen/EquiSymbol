"""Paired enrollment, intervention, retention and failure decisions."""

import pytest
from research.glyph_law.student import translations as t, decision, reserve, retention


def examples(arms):
    data = []
    for corpus in ("opus", "flores"):
        for i in range(10):
            for lang in ("en", "zh"):
                trial = {}
                for a in arms:
                    c = {
                        "address": 0.4,
                        "shared": 0.5,
                        "assistant": 0.75,
                        "solo": 0.45,
                        "guided": 0.52,
                    }.get(a, 0.43)
                    c += (-1) ** (i + (lang == "zh")) * 0.01
                    trial[a] = dict(grades=dict(ended_chrf=c, ended_wrong=0.17, ended=1))
                    if a != "assistant":
                        trial[a + "_inverse"] = trial[a]
                data.append(dict(key=corpus + str(i), corpus=corpus, direction=lang, outputs=trial))
    return data


def test_same_controls_paired_bootstrap():
    data = examples(t.ARMS)
    main = t.estimates(data, n=10, trials=128)
    prior = t.base.estimates(examples(t.base.ARMS), n=10, trials=128)
    t.verify_earlier(main, prior)
    result = t.decision(main)
    assert result["transfer"]["passed"]
    assert result["preservation"]["guided"]["passed"] and not result["text"]["guided"]["passed"]
    assert not result["preservation"]["solo"]["passed"]
    data[0]["outputs"]["guided"]["grades"]["ended"] = 0
    assert t.decision(t.estimates(data, n=10, trials=128))["transfer"]["passed"]
    data[2]["outputs"]["guided"]["grades"]["ended"] = 0
    assert not t.decision(t.estimates(data, n=10, trials=128))["transfer"]["passed"]


def test_new_comparison_and_retention_have_independent_vetoes(monkeypatch):
    data = examples(t.emit.COMPARISON)
    a = t.decision(t.estimates(examples(t.ARMS), n=10, trials=128))
    b = t.decision(t.estimates(data, n=10, trials=128, additional=True))
    assert not b["text"]
    ratios = {k: dict(learned_with_spelling=10.235) for k in t.VISUAL}
    monkeypatch.setattr(retention.exam, "interval", lambda units, x, y: sum(x) - sum(y))
    enrolled = {k: {"numbers/en": [("id", "q", {"exact": 1})]} for k in retention.ARMS}
    guards = retention.preservation(retention.aggregate(enrolled), ["numbers/en"])
    v = decision.quality(a, b, guards, ratios)
    assert v["arms"]["guided"]["qualified"] and v["guidance_advantage"]
    enrolled["guided"]["numbers/en"][0][2]["exact"] = 0
    bad = retention.preservation(retention.aggregate(enrolled), ["numbers/en"])
    assert not decision.quality(a, b, bad, ratios)["arms"]["guided"]["qualified"]
    for row in data:
        row["outputs"]["guided"]["grades"]["ended_chrf"] = 0.1
    failed = t.decision(t.estimates(data, n=10, trials=128, additional=True))
    v = decision.quality(a, failed, guards, ratios)
    assert not v["arms"]["guided"]["qualified"] and not v["guidance_advantage"]
    ratios["guided"]["learned_with_spelling"] = 9.99
    assert not decision.quality(a, b, guards, ratios)["arms"]["guided"]["qualified"]
    data[0]["key"] = "different"
    with pytest.raises(AssertionError):
        t.estimates(data, n=10, trials=128, additional=True)


def test_source_rotation_exclusion_before_cutoff():
    def row(c, i, en, zh):
        return dict(corpus=c, rank=i, en=en, zh=zh)

    pool = [
        row("flores", 1, "duplicate", "蓝色"),
        row("opus", 4, "duplicate", "黄"),
        row("opus", 1, "near", "绿"),
        row("flores", 3, "last", "红"),
        row("opus", 2, "before", "黑"),
        row("opus", 3, "early", "白"),
    ]
    rows, summary = reserve.choose(
        pool,
        [[True, False] if r["en"] == "near" else [False, False] for r in pool],
        {reserve.base.panel.norm("before")},
        count=2,
    )
    assert [r["en"] for r in rows] == ["early", "duplicate", "last"]
    assert summary["opus"]["screened_out"] == summary["flores"]["previous_or_duplicate"] == 1
