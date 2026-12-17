"""Independent recount of every paired page, boundary map and target set."""

from __future__ import annotations
from collections import Counter
import sys
from time import perf_counter
import numpy as np
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.question_change import paths as d
from research.stream_legend import sha
from . import course as c, batches as b

OUT = c.PUBLIC / "validation.json"


def main(pin):
    root = bounds(8, False)
    start = perf_counter()
    doc = c.verify(pin)
    before, index, labels, pairs = d.raw()
    d.check(d.COURSE / "keys", d.read(d.POPULATION, before["bindings"]["population"])["private"]["keys"])
    raw = np.memmap(d.COURSE / "keys", "<u2", "r")
    changed = np.memmap(c.HOME / "ink", "<u2", "r")
    address = np.memmap(c.HOME / "map", "<i2", "r")
    targets = np.memmap(c.HOME / "spans", "<i4", "r")
    rows, plan = b.plan(doc["counts"])
    count = Counter()
    for i in range(len(rows)):
        r, begin, base, n, first, k, _ = map(int, rows[i])
        _, ptr, q, p, offset, n_gold = map(int, index[r])
        assert r == pairs[i // 2, i % 2]
        page = changed[base + q : base + q + n]
        f = address[begin : begin + p + q].astype(np.int64)
        assert np.array_equal(f[:q], np.arange(q)) and np.array_equal(
            raw[ptr : ptr + q], changed[base : base + q]
        )
        f = f[q:] - q
        assert f[0] == 0 and f[-1] == n - 1 and (np.abs(np.diff(f) * 2 - 1) == 1).all()
        old = raw[ptr + q : ptr + p + q]
        changes = page[f] != old
        assert len(np.unique(f[changes])) == 4 and len(np.unique(page[f[changes]])) == 4
        assert not any(v in old for v in np.unique(page[f[changes]]))
        carried = set()
        for j in labels[offset : offset + n_gold].tolist():
            x, y = divmod(j, 96)
            ends = int(f[x]), int(f[x + y])
            assert 0 <= ends[0] <= ends[1] < n and ends[1] - ends[0] <= y
            if not carried:
                assert ends[0] == ends[1] and changes[x : x + y + 1].all()
            carried.add(ends)
        got = targets[first : first + k]
        assert {(j // 96, j // 96 + j % 96) for j in got.tolist()} == carried and len(carried) == k
        if i % 2 == 0:
            shared = (f, page, carried)
        else:
            assert np.array_equal(f, shared[0]) and np.array_equal(page, shared[1])
            assert carried.isdisjoint(shared[2])
        count.update(dict(rows=1, gold=n_gold, coalesced=n_gold - k, old=p, new=n, regions=4))
    ids = np.arange(len(rows))
    for view in (True, False):
        assert np.array_equal(
            np.sort([i for block, flag in plan if flag == view for i in block.ids]), ids
        )
    assert count["coalesced"] == doc["counts"]["merged_targets"]
    assert count["rows"] == len(pairs) * 2 and count["new"] == 2 * doc["counts"]["new_page"]
    report = dict(
        course=pin,
        bindings={
            x: sha("research/mark_transport/" + x) for x in ("audit.py", "batches.py", "course.py")
        },
        checks=count,
        batches=len(plan),
        max_physical=max(x.width for x, _ in plan),
        max_lexical=max(x.tokens for x, _ in plan),
        cost=receipt(root, start),
    )
    d.save(OUT, report)
    print(report, sha(OUT), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
