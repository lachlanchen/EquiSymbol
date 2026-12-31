"""Check that classroom order is matched even across width boundaries."""

import numpy as np
import torch

from research.crossed_lessons import learning as learn, train


def dummy(n, base, offset, paired):
    a = learn.Books.__new__(learn.Books)
    a.n = n
    a.width = 50 + (np.arange(n) * 13 + base) % 200
    a.groups = a.width // 3
    a.competitors = paired if paired else None
    a.pages = np.zeros((n, 2), dtype=int)
    sizes = 1 + (np.arange(n) + offset) % base
    a.pages[:, 1] = sizes
    a.pages[:, 0] = np.cumsum(sizes) - sizes
    a.views = int(sizes.sum())

    def build(rows):
        spans = np.concatenate(
            [np.arange(a.pages[i, 0], sum(a.pages[i])) for i in rows]
        )
        return learn.old.Batch(
            np.array(rows),
            spans,
            int(a.width[rows].max()),
            int(a.groups[rows].max()),
            int(sizes[rows].max()),
        )

    a.batch = build
    return a


def test_packing_and_both_plans():
    a = dummy(208, 3, 0, False)
    b = dummy(104, 4, 2, True)
    c = dummy(104, 5, 3, True)
    books = (None,) * 4 + (a, b, c)
    old = [learn.Task(i % 4, a.batch([i])) for i in range(100)]
    plans = learn.matched(books, old)
    u = plans["ordinary"][1]
    v = plans["crossed"][1]
    assert learn.common(u) == learn.common(v)
    assert learn.old.digest(u) != learn.old.digest(v)
    assert sum(z.part < 4 for z in v) == 20
    assert len(u) == len(v)
    assert learn.old.digest(v) == learn.old.digest(
        learn.matched(books, old)["crossed"][1]
    )
    for x, y in zip(u, v, strict=True):
        assert x.part == y.part
        assert len(x.batch.windows) <= 32 and len(y.batch.windows) <= 32
        assert np.array_equal(x.batch.documents, y.batch.documents)
        if x.part >= 5:
            rows = x.batch.documents
            assert np.array_equal(rows[::2] ^ 1, rows[1::2])
        if x.part != 6:
            assert x.stamp() == y.stamp()
    assert plans["ordinary"][0][6] is b
    assert plans["crossed"][0][6] is c


def test_pair_objective_also_applied_to_switched_lessons(monkeypatch):
    events = []

    def paired(arm, net, opt, lessons, task, i, n):
        events.append((arm, task.part, lessons[task.part], task.batch))
        return torch.ones(6)

    monkeypatch.setattr(train.bridge, "update", paired)
    for i in (4, 5, 6):
        out = train.update(None, None, None, range(7), learn.Task(i, i + 10), 0, 3)
        assert out.shape == (8,) and out.sum() == 6
    assert events == [("paired", 4, 4, 14), ("paired", 5, 5, 15), ("paired", 5, 6, 16)]
