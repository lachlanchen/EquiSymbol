"""Measure the span support before and after contracting a pictured passage."""

from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.question_change import paths as d
from . import batches as b, course as c, train

RULE = "f6176851bd4dc9f08128518500cb17df964ce10ecc5a7fb93de86bd58a34b85d"
PROOF = Path("research/formal/StreamMarkTransport.lean")


def reach(f, width):
    last = len(f) - 1
    assert width >= 1 and f[0] == 0
    differences = np.diff(f)
    assert np.all((differences == 0) | (differences == 1))
    left = np.r_[0, np.flatnonzero(differences) + 1]
    right = np.r_[left[1:] - 1, last]
    lo = np.arange(len(left))
    limit = np.minimum(lo + width - 1, len(left) - 1)
    first = f[np.minimum(left + width - 1, last)]
    full = f[np.minimum(right + width - 1, last)]
    assert np.all((lo <= first) & (first <= full) & (full <= limit))
    return first, full, limit


def enumerate_paths(f, width):
    # Separate reference: take the union of all endpoints, not the
    # multiplicities of intervals or the maximum in each row.
    first, full, limit = reach(f, width)
    seen = set()
    early = set()
    for i, u in enumerate(f.tolist()):
        for j in range(i, min(len(f), i + width)):
            v = int(f[j])
            seen.add((u, v))
            if i == 0 or f[i - 1] != u:
                early.add((u, v))
    assert seen == {(i, j) for i, y in enumerate(full) for j in range(i, y + 1)}
    assert early == {(i, j) for i, y in enumerate(first) for j in range(i, y + 1)}
    assert len(seen - early) == int(np.sum(full - first))
    assert sum(min(width, len(limit) - i) for i in range(len(limit))) - len(seen) == int(
        np.sum(limit - full)
    )
    return len(seen)


def tiny():
    tests = maps = 0
    for n in range(1, 9):
        for steps in product(range(2), repeat=n - 1):
            f = np.cumsum((0,) + steps)
            maps += 1
            for width in range(1, n + 2):
                enumerate_paths(f, width)
                tests += 1
    return {"maps": maps, "map_width_combinations": tests}


def band(n, width):
    k = min(n, width)
    return k * (k + 1) // 2 + k * (n - k)


def main():
    start = perf_counter()
    root = bounds(4, False)
    d.check(c.PUBLIC / "support.md", RULE)
    proof = c.PUBLIC / "theory.json"
    cert = c.read(proof)
    d.check(PROOF, cert["modules"][str(PROOF)]["source"])
    card = c.verify(b.COURSE)
    d.read(c.PUBLIC / "validation.json", train.PREP)
    old, both = d.raw()[1::2]
    idx = np.load(c.HOME / "index.npy", allow_pickle=False)
    maps = np.memmap(c.HOME / "map", "<i2", "r")
    gold = np.memmap(c.HOME / "spans", "<i4", "r")
    assert len(maps) == card["counts"]["old_cells"] and len(gold) == card["counts"]["targets"]
    assert np.array_equal(idx["original"], both.ravel())
    assert np.array_equal(idx["address"] + idx["count"], idx["count"].cumsum())
    little = tiny()
    by = {g: Counter() for g in d.NAMES}
    maxima = Counter()
    checks = []
    for t in range(0, len(idx), 2):
        rid, s, _, m, head, k, changed = map(int, idx[t])
        rid2, s2, _, m2, _, k2, changed2 = map(int, idx[t + 1])
        a, _, q, n, _, _ = map(int, old[rid])
        a2, _, q2, n2, _, _ = map(int, old[rid2])
        assert (a, n, m, changed) == (a2, n2, m2, changed2) and changed == 1
        f = maps[s + q : s + q + n].astype(np.int64) - q
        assert f[-1] == m - 1 and np.array_equal(f, maps[s2 + q2 : s2 + q2 + n] - q2)
        first, full, limit = reach(f, d.SPAN)
        name = d.NAMES[a]
        counts = by[name]
        missing = limit - full
        maxima[name] = max(maxima[name], int(missing.max()))
        old_size = band(n, d.SPAN)
        new_size = band(m, d.SPAN)
        visible = int(np.sum(full - np.arange(m) + 1))
        assert old_size >= new_size and new_size - visible == int(missing.sum())
        if counts["pairs"] < 2:
            assert enumerate_paths(f, d.SPAN) == visible
            checks.append(
                {"collection": name, "pair_ordinal": t // 2, "intervals": old_size, "images": visible}
            )
        answers = gold[head : head + k + k2]
        i, offset = np.divmod(answers, d.SPAN)
        j = i + offset
        assert np.all((0 <= i) & (i < m)) and np.all(j <= full[i])
        counts.update(
            dict(
                pairs=1,
                affected=int(bool(np.any(missing))),
                old_letters=n,
                new_letters=m,
                affected_starts=int(np.count_nonzero(missing)),
                old_band=old_size,
                new_band=new_size,
                supported=visible,
                added=new_size - visible,
                lost_with_first=int(np.sum(full - first)),
                gold_supported=len(answers),
                gold_lost_with_first=int(np.count_nonzero(j > first[i])),
            )
        )
    total = sum(by.values(), Counter())
    assert len(checks) == 2 * len(by) and total["gold_supported"] == len(gold)
    assert {n: h["pairs"] for n, h in by.items()} == card["corpora"]
    assert (total["old_letters"], total["new_letters"]) == (
        card["counts"]["old_page"],
        card["counts"]["new_page"],
    )
    summary = dict(
        total,
        largest_difference=max(maxima.values()),
        affected_page_fraction=total["affected"] / total["pairs"],
        added_fraction=total["added"] / total["new_band"],
    )
    cost = receipt(root, start)
    assert not cost["swap_bytes"]
    d.save(
        c.PUBLIC / "support.json",
        dict(
            plan=RULE,
            course=b.COURSE,
            validation=train.PREP,
            theory=d.digest(proof),
            code=d.digest(__file__),
            band=d.SPAN,
            by_source=by,
            largest_by_source=maxima,
            exhaustive=checks,
            tiny=little,
            counts=summary,
            cost=cost,
        ),
    )
    print(summary, little, cost)


if __name__ == "__main__":
    main()
