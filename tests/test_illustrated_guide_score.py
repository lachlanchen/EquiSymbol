import pytest
from research.illustrated_guide import grade
from equisymbol.visual_dialogue import reattach as vis


def sample(parts, stop="close", forced=None):
    return dict(
        answer=dict(
            record=dict(
                parts=parts,
                stop=stop,
                valid=stop == "close",
                feedback=([0] * len(parts) + [1]),
            )
        ),
        page=dict(slots=["a", "b"]),
        forced=forced,
    )


def test_full_glyph_and_name():
    targets = [dict(mark="b", text="Seal script"), dict(mark="a", text="青")]
    parts = [
        dict(mark="b"),
        dict(text="  Seal\nｓｃｒｉｐｔ  "),
        dict(mark="a"),
        dict(text="青"),
    ]
    result = grade.grade(sample(parts), targets)
    assert result["exact"] and result["addresses"] == [2, 1]
    assert not grade.grade(sample(parts), targets, source=False)["exact"]
    assert not grade.grade(sample(parts, "cap"), targets)["exact"]
    assert not grade.grade(sample([dict(text="Here"), *parts]), targets)["exact"]
    assert not grade.grade(sample([*parts, dict(text="extra")]), targets)["exact"]
    assert not grade.grade(sample(parts[::-1]), targets)["exact"]
    assert not grade.grade(sample(parts[:1], forced="b"), targets[:1])["exact"]
    bad = [parts[0], parts[-1], parts[2], parts[1]]
    result = grade.grade(sample(bad), targets)
    assert not result["exact"] and result["ink"]


def test_two_captions_both_required():
    q = dict(question="key", task="intervention", supplied=["b", "a"])
    x = dict(questions=[None, None, q], rows=["a", "b"], images=["p"])
    truth = [dict(mark="b", text="Seal script"), dict(mark="a", text="青")]

    def item(action, truth):
        entry = sample(
            [dict(mark=truth["mark"]), dict(text=truth["text"])], forced=truth["mark"]
        )
        entry["kind"] = action
        entry["page"]["rgb"] = "p"
        return entry

    r = dict(
        index=2,
        question="key",
        views=[item(a, t) for a in ("supplied", "displaced") for t in truth],
    )
    assert grade.one(x, r, 2, truth)["supplied"]["complete"]
    r["views"][0]["answer"]["record"]["parts"][1]["text"] = "不"
    assert not grade.one(x, r, 2, truth)["supplied"]["complete"]
    assert grade.one(x, r, 2, truth)["displaced"]["complete"]
    with pytest.raises(AssertionError):
        grade.one(x, r, 2, truth[::-1])


def test_both_domains_and_languages():
    data = {p: {} for p in ("sign", "word")}
    for p in data:
        for t in grade.TASKS:
            arms = {k: {} for k in vis.ARMS}
            pairs = {
                "supplied": dict(lower=0.1),
                "return/rotation": dict(lower=0.0),
                "return/displacement": dict(lower=0.1),
            }
            for k in arms:
                arms[k] = {"actual": {"family": 0.75}, "rotated": {"family": 0.8}}
            data[p][t] = dict(metrics=arms, paired=pairs)
    result = grade.decision(data)
    assert result["choice"] == "return" and result["improved"]
    data["word"]["intervention"]["paired"]["supplied"]["lower"] = 0
    assert grade.decision(data)["choice"] == "address"
    for k in vis.ARMS:
        data["sign"]["specific"]["metrics"][k]["actual"]["family"] = 0.5
    assert not grade.decision(data)["qualified"]
