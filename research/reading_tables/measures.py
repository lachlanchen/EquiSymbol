"""Compile source and training labels into fixed tensors. No model state is required."""

from collections import Counter
import sys
import numpy as np
from . import study as s
from .study import c
from .lessons import PLAN
from equisymbol.reading_tables import pattern


def build(items):
    n = len(items)
    slots = max(len(q["grid"]) * len(q["grid"][0]) for q in items)
    alternatives = max(len(q["grid"][0]) - 1 for q in items)
    data = dict(
        values=np.zeros((n, slots, pattern.NP), np.float32),
        exists=np.zeros((n, slots), np.bool_),
        query=np.zeros((n, pattern.BAG), np.int32),
        titles=np.zeros((n, alternatives, pattern.BAG), np.int32),
        measures=np.zeros((n, alternatives, pattern.NF), np.float32),
        mask=np.zeros((n, alternatives), np.bool_),
        key=np.zeros(n, np.int64),
        column=np.full(n, -100, np.int64),
    )
    # The sentinel on an absent request keeps the unused field softmax finite.
    data["mask"][:, 0] = True
    counts = Counter()
    for i, row in enumerate(items):
        where = pattern.locate(row["grid"], row["request"])
        m = len(where.indexes)
        data["values"][i, :m] = where.features
        data["exists"][i, :m] = True
        if row["label"] is not None:
            y, key, col = row["label"]
            index = where.indexes.index((y, key))
            data["key"][i] = 1 + index
            opt = pattern.compare(where, index)
            k = len(opt.columns)
            data["query"][i] = opt.question
            data["titles"][i, :k] = opt.headings
            data["measures"][i, :k] = opt.features
            data["mask"][i, :k] = True
            data["column"][i] = opt.columns.index(col)
        counts[row["group"]] += 1
        if (i + 1) % 4096 == 0:
            print(i + 1, n, flush=True)
    return data, counts


def main(pin):
    t, b, lessons = s.begin(
        "measures",
        [
            s.R / "measures.py",
            s.E / "pattern.py",
            s.R / "lessons.py",
            c.check(s.A / "learning.md", PLAN),
        ],
        "lessons",
        pin,
    )
    items = s.lines("lessons.jsonl.gz", lessons)
    arrays, counts = build(items)
    assert len(items) == lessons["rows"] and counts == lessons["counts"]
    assert (
        int((arrays["column"] == -100).sum())
        == int((arrays["key"] == 0).sum())
        == lessons["negatives"]
    )
    assert all(np.all(np.isfinite(x)) for x in arrays.values())
    item = s.W / "measures.npz"
    sha = c.install(item, lambda f: np.savez_compressed(f, **arrays))
    with np.load(item, allow_pickle=False) as q:
        for k, v in arrays.items():
            assert np.array_equal(v, q[k])
    s.finish(
        "measures",
        t,
        b,
        {item.name: sha},
        lessons=pin,
        examples=len(items),
        counts=counts,
        shape={k: list(v.shape) for k, v in arrays.items()},
        candidate_cells=int(arrays["exists"].sum()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
