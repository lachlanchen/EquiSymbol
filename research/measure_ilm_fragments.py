"""Recount the four earlier alignment rules and test two alternatives on frozen book geometry."""

from bisect import bisect_left
from collections import Counter, defaultdict
import sys
import time

import numpy as np

from research.column_phase_sources import read, write, sha, pack, unpack, check
from research.emit_column_phase import L, PRIVATE, FROZEN
from research.assess_column_phase import check_seal
from research.check_ilm_paper import HOME, PUBLIC, RESULT, resources
from radial.ilm.fragments import fragments

ROOT = HOME / "local"
DEST = ROOT / "result.json"
TABLE = ROOT / "pages.jsonl.gz"
PREVIOUS = ("aligned", "exact", "index", "equal")
ALL = PREVIOUS + ("interior", "local")
SEED = 20261230
DRAWS = 10000


def old(a, b, turn, mode):
    """All-pairs reference, including failure of either end."""
    if not a or not b:
        return []
    if mode in ("index", "equal"):
        if mode == "equal" and len(a) != len(b):
            return []
        return [((j, j + 1), (j, j + 1)) for j in range(min(len(a), len(b)))]
    both = []
    for seq in (a, b):
        i = int(turn)
        if any(w[i + 2] != v[i] for w, v in zip(seq, seq[1:])):
            return []
        cuts = [seq[0][i]] + [w[i + 2] for w in seq]
        test = [r - lft for lft, r in zip(cuts, cuts[1:])]
        check(min(test) > 0, "invalid geometry")
        both.append(
            [(v, 0 if mode == "exact" else min(test[max(j - 1, 0) : j + 1])) for j, v in enumerate(cuts)]
        )
    edges = [
        (i, j)
        for i, (x, r) in enumerate(both[0])
        for j, (y, t) in enumerate(both[1])
        if abs(x - y) * 4 <= r and abs(x - y) * 4 <= t
    ]
    if not edges or edges[0] != (0, 0) or edges[-1] != (len(a), len(b)):
        return []
    return [((p, i), (q, j)) for (p, q), (i, j) in zip(edges, edges[1:])]


def index_points(targets):
    pts = sorted((a + r, b + d, i) for i, (a, b, r, d) in enumerate(targets))

    def taken(v):
        x, y, u, w = v
        start = bisect_left(pts, (2 * x,))
        stop = bisect_left(pts, (2 * u,))
        return {k for _, j, k in pts[start:stop] if 2 * y <= j < 2 * w}

    return taken


def locations(cells, targets, vertical):
    count = len(targets)
    taken = index_points(targets)
    scores = {}
    matrix = [([taken(x) for x in a], [taken(x) for x in b]) for a, b in cells]
    for code in ALL:
        classified = Counter()
        detail = set()
        hit = set()
        for (a, b), (c, d) in zip(cells, matrix, strict=True):
            matches = old(a, b, vertical, code) if code in PREVIOUS else fragments(a, b, vertical, code)
            classified["accepted" if matches else "rejected"] += 1
            end_x = end_y = 0
            for (i, u), (j, v) in matches:
                check(end_x <= i < u <= len(a) and end_y <= j < v <= len(b), "crossing or empty")
                end_x = u
                end_y = v
                dx = u - i
                dy = v - j
                classified.update(dict(phase=dx, rate=dy, groups=1, unequal=int(dx != dy)))
                first = {k for pts in c[i:u] for k in pts}
                second = {k for pts in d[j:v] for k in pts}
                if first != second:
                    classified["conflict"] += 1
                elif not first:
                    classified["empty"] += 1
                else:
                    classified["one" if len(first) == 1 else "several"] += 1
                    hit |= first
                    if dx == dy == len(first) == 1:
                        detail |= first
                        classified["exact_pairs"] += 1
        scores[code] = dict(
            **classified,
            covered=len(hit),
            detailed=len(detail),
            coverage=len(hit) / count,
            fine=len(detail) / count,
        )
    return scores


def replay(table):
    out = []
    for prev, gold, h in zip(
        unpack(table), unpack(L / "targets.jsonl.gz"), unpack(PRIVATE), strict=True
    ):
        page = h["complete"]
        check(h["source"] == prev["source"] and page["input"] == prev["pixels"], "source")
        data = [(record["phase"]["boxes"], record["rate"]["boxes"]) for record in page["pred"]]
        targets = [v for line in gold["rows"] for v in line["boxes"]]
        check(len(targets) == prev["targets"], "ground")
        scores = locations(data, targets, page["plan"]["v"])
        for control, prior in prev["scores"].items():
            for k, v in prior.items():
                check(scores[control].get(k, 0) == v, "original mismatch")
        rec = {k: prev[k] for k in ("source", "book", "part", "leaf", "effect", "targets", "rows")}
        rec.update(phase=prev["measurements"][0]["n"], rate=prev["measurements"][1]["n"], scores=scores)
        out.append(rec)
    return out


def aggregate(values):
    names = sorted({str(v["leaf"]) for v in values})
    g = np.asarray([names.index(str(v["leaf"])) for v in values])
    n = len(names)
    grid = np.random.default_rng(SEED).integers(0, n, (DRAWS, n))
    size = np.bincount(g)

    def interval(delta):
        s = np.bincount(g, weights=delta)
        means = s[grid].sum(1) / size[grid].sum(1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        return dict(mean=float(delta.mean()), lo=float(lo), hi=float(hi))

    table = {}
    items = {}
    for mode in ALL:
        totals = Counter()
        for page in values:
            totals.update(page["scores"][mode])
        valid = totals["groups"] - totals["empty"]
        table[mode] = dict(
            totals,
            disagreement=totals["conflict"] / valid if valid else None,
            phase_retained=totals["phase"] / sum(v["phase"] for v in values),
            rate_retained=totals["rate"] / sum(v["rate"] for v in values),
        )
        for k in ("coverage", "fine"):
            items[k, mode] = np.array([v["scores"][mode][k] for v in values])
            table[mode][k] = float(items[k, mode].mean())
    gap = {
        f"{to}-{base}": {k: interval(items[k, to] - items[k, base]) for k in ("coverage", "fine")}
        for to in ("local", "interior")
        for base in PREVIOUS
    }
    primary = gap["local-aligned"]["fine"]
    gate = (primary["lo"] > 0 if values[0]["book"] == "ayto" else primary["mean"] >= -0.01) and table[
        "local"
    ]["disagreement"] <= table["index"]["disagreement"]
    return dict(
        pages=len(values),
        leaves=n,
        marks=sum(v["targets"] for v in values),
        methods=table,
        paired=gap,
        qualifies=bool(gate),
    )


def check_pins(receipt, plan):
    files = (
        RESULT,
        PUBLIC,
        FROZEN,
        ROOT / "protocol.md",
        ROOT / "theory.json",
        "research/measure_ilm_fragments.py",
        "radial/ilm/fragments.py",
        "tests/test_ilm_fragments.py",
        "radial/ilm/correspondence.py",
        "research/check_ilm_paper.py",
    )
    check(sha(RESULT) == receipt and sha(ROOT / "protocol.md") == plan, "independent seals")
    check(sha(PUBLIC) == read(RESULT)["ledger"], "prior answers")
    check_seal(read(RESULT)["binds"][str(FROZEN)])
    return {str(x): sha(x) for x in files}


def main(receipt, plan):
    start = time.perf_counter()
    check(not DEST.exists() and not TABLE.exists(), "assessment exists")
    pinned = check_pins(receipt, plan)
    out = replay(PUBLIC)
    check(len(out) == 287, "all original pages")
    found = defaultdict(list)
    for p in out:
        found[p["book"] + "/" + p["part"]].append(p)
    groups = {k: aggregate(v) for k, v in sorted(found.items())}
    original = read(RESULT)["groups"]
    for k, v in groups.items():
        for m in PREVIOUS:
            for key, prior in original[k]["methods"][m].items():
                actual = v["methods"][m].get(key, 0)
                check(actual == prior or abs(actual - prior) < 1e-14, "split recount")
    passed = all(v["qualifies"] for k, v in groups.items() if k.endswith("/test"))
    check(check_pins(receipt, plan) == pinned, "bindings changed")
    cost = dict(seconds=time.perf_counter() - start, cpu=time.process_time(), **resources())
    check(not cost["swap.peak"] and cost["max"] <= 5 << 30 and cost["seconds"] < 2700, "cost")
    pack(TABLE, out)
    write(
        DEST,
        dict(
            binds=pinned,
            ledger=sha(TABLE),
            seed=SEED,
            draws=DRAWS,
            pages=len(out),
            groups=groups,
            passes=passed,
            cost=cost,
        ),
    )
    print(sha(DEST), passed, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
