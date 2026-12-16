"""Answer metrics, clustered uncertainty, hard decision and release guard."""

import numpy as np
import pytest
from research.reading_across_pages import score as s


def test_words():
    assert s.lexical("The BLUE, rose!", "a blue rose") == (1, 1.0)
    assert s.lexical("YeS", "YES, because") == (0, 0)
    assert s.lexical("no.", "no.") == (1, 1)
    assert s.lexical("a the an", "") == (1, 0)
    assert s.lexical(None, "") == (0, 0)
    assert s.lexical("blue blue rose", "rose pink blue") == (0, 2 / 3)
    label = dict(answer="cat", present=[1], pair=None)
    item = dict(chosen=[1, 0], address=None, issue=None, text="cat")
    m = s.measure(item, label)
    assert m["exact"] and m["contains"] and not m["correct_pair"] and not m["joint"]
    label["pair"] = [0, 1]
    assert s.measure(item, label)["joint"]
    assert "recall" not in s.measure(item, label, False)


def points():
    rows = []
    for i, group in enumerate([0, 0, 1, 2, 3, 3, 3, 3]):
        methods = {}
        for j, arm in enumerate(s.emit.LAYERS):
            keys = s.CATEGORIES if arm != "all" else ("f1", "exact")
            methods[arm] = {k: int((i + j) % 4 < 2) for k in keys}
        rows.append(dict(cluster=(group,), scores=methods))
    return rows


@pytest.mark.parametrize("grouped", [True, False])
def test_percentile(grouped):
    rows = points()
    counts = s.interval(rows, grouped, 177)
    idx = [[0, 1], [2], [3], [4, 5, 6, 7]] if grouped else [[i] for i in range(8)]
    rng = np.random.Generator(np.random.PCG64(603000))
    delta = np.array([r["scores"]["linked"]["exact"] - r["scores"]["individual"]["exact"] for r in rows])
    sampled = [
        np.mean(delta[[i for j in a for i in idx[j]]])
        for a in rng.integers(len(idx), size=(177, len(idx)))
    ]
    assert counts["units"] == len(idx)
    result = counts["linked_minus"]["individual"]["exact"]
    np.testing.assert_allclose(result["interval"], np.percentile(sampled, [2.5, 97.5]))
    assert result["mean"] == np.mean(delta)
    assert sum(result[k] for k in ["positive", "negative", "equal"]) == 8


def test_decision():
    rows = points()
    for r in rows:
        for arm, catalog in r["scores"].items():
            for key in catalog:
                catalog[key] = int(arm == "linked")
    counts = s.interval(rows, False, 35)
    timing = {"all": {"seconds": 14}, "linked": {"seconds": 12}}
    assert s.decision(counts, timing)["recommend"]
    counts["linked_minus"]["all"]["exact"]["interval"][0] = -0.03
    assert s.decision(counts, timing)["recommend"]
    counts["linked_minus"]["individual"]["f1"]["interval"][0] = 0.0
    assert not s.decision(counts, timing)["recommend"]


def test_before_open(monkeypatch, tmp_path):
    dummy = tmp_path / "test.json"
    dummy.write_text("{}")
    monkeypatch.setattr(s.emit, "OUT", dummy)
    monkeypatch.setattr(s.data, "files", lambda: pytest.fail("labels were opened"))
    with pytest.raises(ValueError, match="optical"):
        list(s._gold("1" * 64, []))
