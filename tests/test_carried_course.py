"""The bridge reply changes the page-B question, never its pixels."""

import numpy as np
import pytest

from research.carried_answer import course as q
from research.carried_answer import learning as learn
from research.carried_answer.train import update


def example():
    return [
        dict(
            source="wiki",
            id="01",
            first="Lee wrote B. B is in print.",
            second="B appeared in Rome, outside Rome.",
            whole="Where was Lee's novel published?",
            entity="B",
            final="Rome",
        ),
        dict(
            source="wiki",
            id="02",
            first="May wrote City.",
            second="City appeared in Kiel.",
            whole="Where was May's novel published?",
            entity="City",
            final="Kiel",
        ),
    ]


def test_same_question_same_receiver():
    a = example()
    rows = list(q.records(a))
    assert len(rows) == len({r["id"] for r in rows}) == 6
    for j, x in enumerate(a):
        u, v, w = rows[3 * j : 3 * j + 3]
        assert u["question"] == w["question"] == x["whole"]
        assert v["question"] == x["entity"] + " " + x["whole"]
        assert v["passage"] == a[0]["second"] + " " + a[1]["second"]
        assert w["passage"] == u["passage"] + " " + v["passage"]
        assert v["contrast"] == rows[4 - 3 * j]["sites"]
        for r in (u, v, w):
            target = x["entity"] if r is u else x["final"]
            assert all(r["passage"][lo:hi] == target for lo, hi in r["sites"])
            views, windows = q.build.windows(r)
            assert sum(map(len, windows)) == len(r["sites"])
    assert [len(r["sites"]) for r in rows] == [2, 2, 2, 1, 1, 1]


def test_refuse_missing_and_overlength():
    a = example()
    a[1]["entity"] = "Nonexistent"
    with pytest.raises(ValueError):
        list(q.records(a))
    a[1]["whole"] = "Q" * 255
    with pytest.raises(AssertionError):
        list(q.records(a))


def test_partner_packing():
    class Batch:
        def __init__(self, rows):
            self.documents = self.windows = np.asarray(rows)

    lesson = learn.Books.__new__(learn.Books)
    n = lesson.n = lesson.views = 106
    lesson.width = lesson.groups = np.full(n, 445)
    lesson.pages = np.ones((n, 2))
    lesson.batch = Batch
    for pair in (False, True):
        lesson.competitors = np.zeros(n) if pair else None
        batches = lesson.plan(1)
        order = np.concatenate([x.documents for x in batches])
        assert all(len(x.windows) <= 32 for x in batches)
        assert np.array_equal(
            order, np.concatenate([x.documents for x in lesson.plan(1)])
        )
        assert not np.array_equal(
            order, np.concatenate([x.documents for x in lesson.plan(2)])
        )
        if pair:
            assert np.array_equal(order[::2] ^ 1, order[1::2])


def test_route_old_and_new_updates(monkeypatch):
    from types import SimpleNamespace

    import torch

    from research.carried_answer import train

    recorded = []

    def older(*args):
        recorded.append("old")
        return torch.ones(8)

    def paired(arm, *args):
        recorded.append(arm)
        return torch.ones(6)

    monkeypatch.setattr(train.rehearse, "update", older)
    monkeypatch.setattr(train.bridge, "update", paired)
    for j in range(6):
        x = update(None, None, None, None, SimpleNamespace(part=j), 1, 2)
        assert x.shape == (8,) and x.sum() == (8 if j < 4 else 6)
    assert recorded == ["old"] * 4 + ["paired"] * 2
