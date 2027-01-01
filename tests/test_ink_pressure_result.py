"""Paired estimates and independently reconstructed grade logic on tiny synthetic packets."""

from collections import defaultdict
import pytest
import numpy as np

from research.ink_pressure import check as a, grade as g, freeze


def test_geometric_definitions_are_different():
    text = "甲乙丙丁戊己"
    boxes = [(i + 0.5, 1.5) for i in range(len(text))]
    out = dict(
        stop="complete", word=None, answer={"text": text[:5]}, boxes=[[1, 1, 6, 2]]
    )
    # Four shared centres, five in each set. The union contains six.
    assert g.marks(out, text, [(0, 5)], dict(boxes=boxes)) == (False, True)
    assert a.location(out, text, [(0, 5)], boxes) == (False, True)
    out["boxes"] = [[1, 1, 5, 2]]
    assert g.marks(out, text, [(0, 5)], dict(boxes=boxes)) == (True, True)
    out["word"] = 2
    assert g.marks(out, text, [(0, 5)], dict(boxes=boxes)) == (False, False)


def test_alternative_cannot_lend_its_location():
    out = dict(
        stop="complete", word=None, answer={"text": "甲乙"}, boxes=[[2, 0, 4, 1]]
    )
    points = [(i, 0) for i in range(4)]
    assert g.marks(out, "甲乙丙丁", [(0, 2), (2, 4)], dict(boxes=points)) == (
        False,
        False,
    )


def test_existing_controls():
    x = dict.fromkeys(
        (
            "id",
            "position",
            "view",
            "arm",
            "source",
            "questions",
            "group",
            "read",
            "displaced",
        ),
        "k",
    )
    x["events"] = [{"answer": {"sha": "a"}, "probability": 0.25}]
    y = {**x, "events": [{"answer": {"sha": "a"}, "probability": 0.5}]}
    assert freeze.compare(x, y) == 0.25
    y["events"][0]["answer"]["sha"] = "b"
    with pytest.raises(AssertionError):
        freeze.compare(x, y)


def test_decision(monkeypatch):
    monkeypatch.setattr(g.p, "EARLIER", {"story": 3, "en": 3, "zh": 3})
    rows = []
    seen = defaultdict(dict)
    for group in ("story", "en", "zh", "intact", "other", "typed"):
        typed = group == "typed"
        for mode in ("typed",) if typed else g.s.SESSIONS:
            for view in ("plain",) if typed else ("x", "y"):
                for i in range(3):
                    score = 0 if mode == "hands" or group == "other" else 1
                    events = [
                        dict(
                            delivered=True,
                            readable=True,
                            exact=bool(score),
                            f1=score,
                            learned=False,
                        ),
                        dict(
                            delivered=True,
                            readable=True,
                            exact=False,
                            f1=0.0,
                            learned=False,
                        ),
                    ]
                    located = [bool(score), False] if group in g.FACES else None
                    row = dict(
                        mode=mode,
                        view=view,
                        group=group,
                        i=i,
                        id=str(i),
                        edits=1 - score,
                        marks=2,
                        events=events,
                        both=False,
                        placed=located,
                        legacy=located,
                        opened=0.5,
                        seconds=1,
                        changed=False,
                    )
                    rows.append(row)
                    loc = score / 2 if located else 0
                    seen[group, mode][i, view] = np.array(
                        [score / 2, 0, score / 2, 1, 1, (score - 1) / 2, loc, loc]
                    )
    summary, contrasts = g.results(rows, 3)
    decision = g.decision(summary, contrasts, True)
    data = dict(summary=summary, differences=contrasts, decision=decision)
    assert decision["pending_recount"] == a.approve(data) == "pressure"
    assert a.replay(seen, data)[1] == 0
    assert g.decision(summary, contrasts, False)["pending_recount"] is None


def test_interval_clusters_fonts():
    def rows(i, j, k):
        return dict(
            id=str(i),
            i=i,
            view=str(j),
            events=[dict(exact=k, f1=k, delivered=True, readable=True)] * 2,
            edits=1 - k,
            marks=1,
            both=k,
            placed=None,
            legacy=None,
        )

    lft = [rows(i, j, j) for i in range(2) for j in range(2)]
    rgt = [rows(i, j, 1 - j) for i in range(2) for j in range(2)]
    assert g.diff(lft, rgt)["exact"] == [0.0, 0.0, 0.0]
