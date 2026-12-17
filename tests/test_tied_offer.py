"""Whole-article, paired-question and matched response safeguards for the tied writer."""

import pytest
from research.tied_writing import capture, translation as t


def article_labels():
    rows = []
    for lang, other in t.news.ORDER:
        for i, name in enumerate("aaabbcd"):
            uid = lang + str(i)
            rows.append(dict(id=uid, answer="x-" + uid, source=lang, direction=other, doc=name))
    return rows


def quality(good, ended=1):
    return dict(
        answer=dict(valid=bool(ended), stop="eos" if ended else "cap"),
        grades=dict(ended=ended, ended_chrf=good * ended, ended_wrong=0.05 * ended),
    )


def news_outputs():
    for r in article_labels():
        out = {key: quality(x) for key, x in zip(capture.ARMS, [0.6, 0.4, 0.7], strict=True)}
        out[capture.NEW + "_inverse"] = quality(0.2)
        yield dict(**r, corpus=capture.NEWS, outputs=out)


def test_gain_and_teacher_preservation_are_separate():
    def check(rows, qualified=True):
        return t.assess(capture.NEWS, t.estimates(capture.NEWS, rows, trials=47), qualified)

    examples = list(news_outputs())
    assert check(examples)["preservation"]
    assert not check(examples, False)["gain"]
    for row in examples:
        if row["direction"] == "zh":
            row["outputs"]["shared"] = quality(0.8)
    gates = check(examples)
    assert gates["gain"] and not gates["preservation"]
    examples[0]["outputs"][capture.NEW] = quality(1, 0)
    assert not check(examples)["gain"]


def test_earlier_opposite_directions_are_one_resampling_unit():
    entries = []
    for lang in ("en", "zh"):
        for i in range(8):
            outputs = {a: quality(0.5) for a in ("folded",)}
            outputs[capture.NEW] = quality(int((i % 2 == 0) == (lang == "en")))
            outputs[capture.NEW + "_inverse"] = quality(0.5)
            entries.append(dict(corpus="opus", direction=lang, key=i, outputs=outputs))
    group = t.estimates("fresh", entries, trials=57)
    delta = group["macro"]["difference"]["folded"]
    assert delta["lo"] == delta["hi"] == 0
    entries[-1], entries[-2] = entries[-2], entries[-1]
    with pytest.raises(ValueError):
        t.estimates("fresh", entries, trials=3)


def test_no_overlap_between_fresh_predictions_and_historical_responses():
    assert capture.tasks(capture.NEW) == (
        "wmt20",
        "wmt19",
        "fresh",
        "translations",
        "additional",
        "retention",
        "printed",
    )
    assert all(capture.tasks(k) == ("wmt20",) for k in capture.ARMS[:-1])
    assert capture.same(dict(id=2, reply=1), dict(id=2, reply=3))
    assert not capture.same(dict(id=2, reply=1), dict(id=1, reply=1))


def test_reading_decision_uses_the_same_document_twice_and_preserves_question_effect():
    from research.tied_writing import reading as g

    def item(label, slot, i):
        score = int(label.startswith("tied-") and label != "tied-erased" and (i + slot) % 3 != 2)
        return {"grades": {k: score for k in (*g.past.FIELDS, "f1")}}

    data = [
        dict(
            key=tag,
            scores={
                a: [item(a, slot, i) for slot in range(2)]
                for a in g.LABELS + g.prior.LABELS + g.past.LABELS
            },
        )
        for tag in g.r.NAMES
        for i in range(6)
    ]
    full = g.summarize(data, repeats=61)
    assert g.judge(full)["passes"]
    for group in full["collections"].values():
        d = group["scores"]["tied-glyph"]
        assert d["n"] == 12 and d["exact"] == 8 and d["both"] == 2
    for row in data:
        row["scores"]["tied-erased"] = row["scores"]["tied-glyph"]
    assert not g.judge(g.summarize(data, repeats=61))["passes"]
    for row in data:
        if row["key"] == g.r.NAMES[0]:
            row["scores"]["folded-clean"] = [item("tied-clean", 0, 0)] * 2
    check = g.judge(g.summarize(data, repeats=61))["views"]["clean"]
    assert check["lower"] > 0 and check["worst"] < -0.03 and not check["passes"]


def test_retention_comparison_labels_and_two_point_limit():
    from research.tied_writing import retention as r

    tag = "numbers/en"
    data = {
        a: {tag: [(j, j // 2, dict(exact=int(j != 0 or a != "tied"))) for j in range(50)]}
        for a in r.ARMS
    }
    ref = {tag: dict(n=50, clusters=25, criterion="exact", sums=dict(guided=dict(exact=50)))}
    result = r.aggregate(data, ref, ref)
    assert set(result[tag]["paired"]) == set(r.ARMS) - {"tied"}
    assert all(x["passes"] for x in r.judge(result, [tag]).values())
    result[tag]["sums"]["tied"]["exact"] -= 1
    assert not r.judge(result, [tag])["shared"]["passes"]
    data["tied"][tag][1] = (0, 0, dict(exact=0))
    with pytest.raises(ValueError):
        r.aggregate(data, ref, ref)


def test_safeguards_separate_partial_gains_from_replacement():
    from research.tied_writing import decision as d

    past = {
        k: dict(retains=True, preservation=True)
        for k in ("fresh", "translations", "additional", "wmt19")
    }
    skill = {a: dict(passes=True) for a in ("folded", "address", "shared")}

    def decision():
        return d.quality(dict(gain=True, preservation=True), past, dict(passes=True), skill, True)

    assert decision()["quality_for_replacement"] and not decision()["deployment_changed"]
    skill["shared"]["passes"] = False
    assert decision()["passes"] and not decision()["quality_for_replacement"]
    past["fresh"]["retains"] = False
    assert not decision()["passes"]
    past.pop("additional")
    with pytest.raises(ValueError):
        decision()


def test_physical_pins_required(tmp_path):
    from equisymbol import tied_language as language
    from hashlib import sha256

    raw = b"unrelated-perception"
    fake = tmp_path / "weights"
    fake.write_bytes(raw)
    with pytest.raises(ValueError, match="projections"):
        language.TiedWriting.load(fake, None, fake, sha256(raw).hexdigest(), fake)
    assert sum(language.SIZE.values()) == language.TOTAL == 21132480


def test_tied_news_shares_resamples_and_charges_every_lost_eos():
    rows = list(news_outputs())
    rows[1]["outputs"]["tied"] = quality(1, 0)
    stats = t.estimates("wmt20", rows, trials=59)
    english = stats["groups"]["wmt20_en"]
    gap = english["difference"]["folded"]["mean"]
    ends = english["endings"]["folded"]
    assert abs(ends["gap"] - gap) < 1e-12
    assert ends["patterns"]["right"]["count"] == 1
    assert ends["patterns"]["both"]["count"] == 6
    assert abs(ends["patterns"]["right"]["contribution"] + 0.4 / 7) < 1e-12
