import pytest
from research.visual_lessons import prepare as p, study as s
from research.visual_dialogue import common as c


def test_indices_and_columns(monkeypatch):
    assert len(list(s.jobs())) == 18 and s.ALL == 13056
    assert not any(arm == "original" for task, arm, _ in s.jobs() if task == "scene")
    assert "label" not in p.fields("val") and "label" in p.fields("train")
    with pytest.raises(ValueError):
        p.fields("test")
    with pytest.raises(ValueError):
        s.shards("test")


def test_exchange_first_different():
    items = [dict(rgb=k) for k in "AAAABAAC"]
    p.exchange(items)
    assert [i["donor"] for i in items] == [4, 4, 4, 4, 5, 7, 7, 0]
    with pytest.raises(ValueError):
        p.exchange([dict(rgb="a")] * 3)


def test_bare_comparison():
    assert p.editorial("WHAT is THREE?" + p.EXTRA) == c.identity(" What is three? ")
    blocked = {"photographs": ({"abc"}, {c.identity("Which country?")})}
    row = dict(
        rgb="abc",
        identity=c.identity("Who?"),
        question="Who?",
        source="a",
        row=1,
        shard="k",
    )
    assert p.eligibility(row, ["OK"], blocked, None) == "overlap"
    row["rgb"] = "other"
    assert p.eligibility(row, [], blocked, None) == "empty"
    assert p.rank(row) == p.rank(dict(row, answer="new answer"))
    row["identity"] = c.identity("which COUNTRY?")
    assert p.eligibility(row, ["yes"], blocked, None) == "overlap"
