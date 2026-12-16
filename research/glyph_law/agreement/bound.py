"""Observe the sharp active-length bound on training pictures only."""

from __future__ import annotations

from math import fsum, log2
from itertools import groupby
from time import perf_counter
import sys

import numpy as np

from research.glyph_law.agreement import material as m, sampler as s
from research.glyph_law.inputs import bounds, receipt
from research.stream_legend import sha, write

DEST = m.PUBLIC / "bound.json"
PIN = "d5b6e257863e15039748d5ddbfccfdc91d74fc251829824f6b0ddeef513d070a"
TOLERANCE = 1e-10


def entropy(freq):
    total = int(sum(freq))
    return fsum(int(n) * log2(total / int(n)) for n in freq if n) / total if total else 0.0


def mutual(counts):
    lengths = counts.sum(1).tolist()
    marks = counts.sum(0).tolist()
    n = sum(lengths)
    if not n:
        return 0.0
    return (
        fsum(
            int(v) * log2(int(v) * n / (lengths[i] * marks[j]))
            for i, row in enumerate(counts)
            for j, v in enumerate(row)
            if v
        )
        / n
    )


def reflect(rows):
    if not rows.ndim == 2 or not len(rows) or np.any(rows < 0):
        raise ValueError("Expected a rectangle of occupied prefixes")
    active = rows != 0
    n = active.sum(axis=1, dtype=np.int32)
    j = np.arange(rows.shape[1], dtype=np.int32)[None, :]
    if np.any(active != (j < n[:, None])):
        raise ValueError("Unfilled interior slot")
    return np.take_along_axis(rows, np.where(active, n[:, None] - 1 - j, j), axis=1)


def cube(labels, width, classes):
    n = labels.shape[0]
    length = (labels != 0).sum(1, dtype=np.int32)
    output = np.empty((width, width + 1, classes + 1), dtype=np.int64)
    for i in range(width):
        keys = (classes + 1) * length + labels[:, i]
        shape = (width + 1) * (classes + 1)
        output[i] = np.bincount(keys, minlength=shape).reshape(width + 1, classes + 1)
    assert (output.sum((1, 2)) == n).all()
    return output


def profile(counts):
    slots = []
    for j, q in enumerate(counts):
        count = q.sum(axis=1)
        total = int(count.sum())
        marks = q.sum(0)
        assert not q[: j + 1, 1:].any() and not q[j + 1 :, 0].any()
        active = q[:, 1:]
        b = int(active.sum()) / total
        supplied = fsum(int(n) * entropy(row) for n, row in zip(count, q, strict=True)) / total
        slots.append(
            dict(
                active=b,
                plain=entropy(marks),
                known=supplied,
                binary=entropy([marks[0], total - marks[0]]),
                length=mutual(q),
                occupied=b * mutual(active),
                budget=b * entropy(active.sum(1)),
            )
        )
    return {key: fsum(row[key] for row in slots) for key in slots[0]} | dict(slots=slots)


def evaluate(y):
    _, k = y.shape
    classes = max(k, int(y.max()))

    def law(labels):
        return profile(cube(labels, k, classes))

    opposite = reflect(y)
    assert np.array_equal(y, reflect(opposite))
    first, last = map(law, (y, opposite))
    n = (y != 0).sum(axis=1)
    budget = first["budget"]
    gap = first["plain"] - last["plain"]
    left = law(np.where(np.arange(k) < n[:, None], np.arange(k) + 1, 0))
    right = law(reflect(np.where(np.arange(k) < n[:, None], np.arange(k) + 1, 0)))
    permutation = np.r_[0, np.arange(classes, 0, -1)]
    drifts = [
        first["known"] - last["known"],
        first["binary"] - last["binary"],
        first["budget"] - last["budget"],
        gap - first["length"] + last["length"],
        gap - first["occupied"] + last["occupied"],
        right["plain"] - left["plain"] - budget,
        left["plain"] - right["plain"] + budget,
    ]
    other = cube(opposite, k, classes).transpose(1, 0, 2)
    for view, labels in ((first, y), (last, opposite)):
        permuted = law(permutation[labels])
        for f in ("plain", "known", "binary", "length", "occupied", "budget"):
            drifts.append(view[f] - permuted[f])
        for cell in view["slots"]:
            drifts.extend(
                [
                    cell["plain"] - cell["known"] - cell["length"],
                    cell["length"] - cell["occupied"] - cell["binary"],
                    min(cell["occupied"], 0.0),
                    max(cell["occupied"] - cell["budget"], 0.0),
                ]
            )
    # Each fixed-width subpopulation. Its slots are permuted exactly.
    for size, counts in enumerate(cube(y, k, classes).transpose(1, 0, 2)):
        for j in range(k):
            assert np.array_equal(counts[j], other[size][size - 1 - j if j < size else j])
    drift = max(map(abs, drifts))
    assert drift <= TOLERANCE and abs(gap) <= budget + TOLERANCE
    return dict(
        pairs=len(y),
        lengths=np.bincount(n, minlength=k + 1).tolist(),
        entropy=entropy(np.bincount(n)),
        budget=budget,
        first=first,
        last=last,
        first_minus_last=gap,
        increasing_prefix=left["plain"],
        reflected_prefix=right["plain"],
        max_error=drift,
    )


def conditional(cells):
    n = sum(v["pairs"] for v in cells)
    data = {
        key: fsum(v["pairs"] * v[key] for v in cells) / n
        for key in ("budget", "first_minus_last", "entropy")
    }
    for name in ("first", "last"):
        data[name] = {
            key: fsum(v["pairs"] * v[name][key] for v in cells) / n
            for key in ("plain", "known", "binary", "length", "occupied")
        }
    return dict(**data, pairs=n, groups=len(cells))


def main(external):
    t = perf_counter()
    cg = bounds(4, False)
    if DEST.exists() or sha(m.PUBLIC / "bound.md") != PIN:
        raise ValueError("Require unmodified protocol and a new report")
    manifest = m.check(external)
    with np.load(m.TRAIN, allow_pickle=False) as a:
        y = a["answers"]
    assert y.shape == (s.PAIRS * len(s.CELLS), s.LIMIT)
    mixture = evaluate(y)
    blocks = {
        op + "/" + band: evaluate(y[i * s.PAIRS : (i + 1) * s.PAIRS])
        for i, (op, band) in enumerate(s.CELLS)
    }
    orders = {}
    position = 0
    for op, grp in groupby(s.CELLS, lambda c: c[0]):
        end = position + s.PAIRS * sum(1 for _ in grp)
        orders[op] = evaluate(y[position:end])
        position = end
    assert position == len(y)
    cost = receipt(cg, t)
    assert cost["seconds"] < 300 and not cost["swap_bytes"]
    write(
        DEST,
        dict(
            protocol=PIN,
            code=sha(__file__),
            material=external,
            train=manifest["train"],
            all=mixture,
            operations=orders,
            blocks=blocks,
            given_operation=conditional(orders.values()),
            given_block=conditional(blocks.values()),
            max_error=max(r["max_error"] for r in [mixture, *orders.values(), *blocks.values()]),
            cost=cost,
        ),
    )
    print("terminal", sha(DEST), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
