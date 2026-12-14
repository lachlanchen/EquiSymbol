"""One-to-one geometric matching on complete V8 output, with a leaf-paired recount."""

from __future__ import annotations

from collections import Counter, defaultdict
import sys
import time
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from research.column_phase_sources import PREP, check, read, sha, write, unpack, pack, ARCHIVE, digest
from research.emit_column_phase import L, P, FIT, PRIVATE, FROZEN, bindings, page_rgba, verify

ARMS = ("phase", "rate", "projection")
RESULT = P / "result.json"
PAGES = P / "pages.jsonl.gz"
DRAWS = 10_000
SEED = 851603


def check_seal(pin):
    t = read(FROZEN)
    check(
        pin == sha(FROZEN) and bindings(sha(FIT)) == t["bindings"] and sha(PRIVATE) == t["predictions"],
        "broken release",
    )
    check(sha(L / "targets.jsonl.gz") == read(PREP)["private"]["targets.jsonl.gz"], "broken answers")
    return t


def match(edges, n, m):
    if not edges:
        return np.full(n, -1, np.int64)
    p, q = np.array(edges).T
    graph = csr_matrix((np.ones(len(p)), (p, q)), shape=(n, m))
    return maximum_bipartite_matching(graph, perm_type="column")


def inside(pred, rect):
    x, y, r, d = rect
    cx = (pred[:, 0] + pred[:, 2]) / 2
    cy = (pred[:, 1] + pred[:, 3]) / 2
    return (cx >= x) & (cx < r) & (cy >= y) & (cy < d)


def candidates(rows, pred, vertical, groups=None):
    """All eligible edges. A proposal cannot pay twice even at an exact IoU tie."""
    primary = []
    square = []
    indices = []
    first = 0
    j = int(vertical)
    k = 1 - j
    axis0, axis1 = pred[:, j], pred[:, j + 2]
    side0, side1 = pred[:, k], pred[:, k + 2]
    area = (axis1 - axis0) * (side1 - side0)
    for line, row in enumerate(rows):
        boxes = np.array(row["boxes"], dtype=float)
        r = row["rect"]
        pool = np.flatnonzero((side1 >= r[k]) & (side0 < r[k + 2]) & (axis1 > r[j]) & (axis0 < r[j + 2]))
        if groups is not None:
            pool = pool[groups[pool] == line]
        lo = boxes[:, j, None]
        hi = boxes[:, j + 2, None]
        t = boxes[:, k, None]
        d = boxes[:, k + 2, None]
        center = 0.5 * (t + d)
        ab = np.minimum(hi, axis1[pool]) - np.maximum(lo, axis0[pool])
        extension = np.maximum(hi, axis1[pool]) - np.minimum(lo, axis0[pool])
        hits = (ab * 2 >= extension) & (side0[pool] <= center) & (center < side1[pool])
        overlap = ab * (np.minimum(d, side1[pool]) - np.maximum(t, side0[pool]))
        strict = hits & (3 * overlap >= (hi - lo) * (d - t) + area[pool])
        for ok, record in ((hits, primary), (strict, square)):
            gi, pi = np.nonzero(ok)
            record.extend(zip(first + gi, pool[pi]))
        indices.append(range(first, first + len(boxes)))
        first += len(boxes)
    return match(primary, first, len(pred)), match(square, first, len(pred)), indices


def score(rows, boxes, vertical, limited, groups=None):
    prop = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    check(np.isfinite(prop).all() and np.all(prop[:, :2] < prop[:, 2:]), "bad proposal")
    given = groups is not None
    if given:
        counts = np.bincount(groups, minlength=len(rows))
    else:
        active = np.zeros(len(prop), bool)
        counts = []
        for row in rows:
            local = inside(prop, row["rect"])
            counts.append(int(local.sum()))
            active |= local
        if limited:
            prop = prop[active]
    links, strict, ids = candidates(rows, prop, vertical, groups)
    hit = links >= 0
    types = np.array([m for row in rows for m in row.get("multiple", [False] * len(row["boxes"]))], bool)
    # A line needs all of its intervals, no excess center and the correct sequence.
    # It may be interrupted by a fragment elsewhere in the page's output order.
    span = 0
    ordered = 0
    count_error = 0
    starts = []
    exact_count = 0
    for j, a in enumerate(ids):
        chosen = links[a]
        delta = abs(int(counts[j]) - len(a))
        count_error += delta
        exact_count += int(delta == 0)
        addr = chosen[chosen >= 0]
        if len(addr):
            starts.append(float(np.median(addr)))
        if not delta and len(addr) == len(a):
            span += 1
            if len(a) == 1 or min(np.diff(chosen)) > 0:
                ordered += 1
    inversions = sum(u > v for i, u in enumerate(starts) for v in starts[i + 1 :])
    return dict(
        gold=len(links),
        pred=len(prop),
        outside=len(boxes) - len(prop),
        hit=int(hit.sum()),
        square=int((strict >= 0).sum()),
        multi=int(types.sum()),
        multi_hit=int((hit & types).sum()),
        lines=len(rows),
        complete=span,
        whole=ordered,
        exact_count=exact_count,
        count_abs_error=count_error,
        inversions=inversions,
        comparisons=len(starts) * (len(starts) - 1) // 2,
    )


def f1(x, k="hit"):
    return 2 * x[k] / max(x["gold"] + x["pred"], 1)


def page_record(meta, targets, output):
    check(all(output[k] == meta[k] for k in ("book", "part", "key", "source")), "roster join")
    check(
        targets["pixels"] == meta["pixels"] and [r["rect"] for r in targets["rows"]] == meta["lines"],
        "source substitution",
    )
    rows = targets["rows"]
    vertical = meta["vertical"]
    limited = meta["book"] == "ayto"
    guided = output["guided"]
    full = output["complete"]
    plan = full["plan"]
    legacy = full["legacy"]
    raw = [[x, y, x + w, y + h] for x, y, w, h in legacy["bounds"]]
    scorecard = {}
    for regime, reply, modes in (
        ("auto", full["pred"], ARMS),
        ("line", guided["test"], ARMS + ("empty",)),
    ):
        scores = {}
        for mode in modes:
            boxes = [b for r in reply for b in r[mode]["boxes"]]
            supplied = None
            if regime == "line":
                supplied = np.repeat(np.arange(len(rows)), [len(col[mode]["boxes"]) for col in reply])
            s = score(rows, boxes, vertical, limited, supplied)
            s["collapsed"] = sum(t[mode]["count"] for t in reply) - len(boxes)
            scores[mode] = s
        scorecard[regime] = scores
    scorecard["auto"]["legacy"] = score(rows, raw, vertical, limited)
    # Unique index within one book only. No publisher string or private crop.
    return dict(
        book=meta["book"],
        part=meta["part"],
        page=meta["key"],
        source=meta["source"],
        effect=meta.get("effect", "original"),
        leaf=meta["leaf"],
        actual_vertical=vertical,
        chosen_vertical=plan["v"],
        legacy_vertical=legacy["vertical"],
        columns=len(plan["bands"]),
        supplied_lines=len(rows),
        scores=scorecard,
        ms=full["ms"],
    )


def contrast(pages, regime, alternative, draw):
    vals = np.array(
        [f1(p["scores"][regime]["phase"]) - f1(p["scores"][regime][alternative]) for p in pages]
    )
    units = np.array([p["leaf"] for p in pages])
    key, which = np.unique(units, return_inverse=True)
    weight = np.bincount(which)
    totals = np.bincount(which, weights=vals)
    lo, hi = np.quantile(totals[draw].sum(1) / weight[draw].sum(1), [0.025, 0.975])

    def first(s):
        cases = np.flatnonzero(vals * s > 0)
        if not len(cases):
            return None
        j = int(cases[0])
        return dict(page=pages[j]["page"], source=pages[j]["source"], change=float(vals[j]))

    return dict(
        comparator=alternative,
        leaves=len(key),
        mean=float(vals.mean()),
        interval=[float(lo), float(hi)],
        gains=int((vals > 0).sum()),
        ties=int((vals == 0).sum()),
        losses=int((vals < 0).sum()),
        first_gain=first(1),
        first_loss=first(-1),
        positive=bool(lo > 0),
    )


def group(pages):
    leaves = len(set(r["leaf"] for r in pages))
    draw = np.random.Generator(np.random.PCG64(SEED)).integers(leaves, size=(DRAWS, leaves))
    report = {}
    for regime, modes in pages[0]["scores"].items():
        table = {}
        for arm in modes:
            part = [p["scores"][regime][arm] for p in pages]
            c = Counter()
            for entry in part:
                c.update(entry)
            table[arm] = dict(
                counts=dict(c),
                pooled=f1(c),
                mean=float(np.mean([f1(e) for e in part])),
                square=float(np.mean([f1(e, "square") for e in part])),
                exact_ordered_lines=c["whole"] / max(1, c["lines"]),
                count_mae=c["count_abs_error"] / max(1, c["lines"]),
            )
        diffs = {a: contrast(pages, regime, a, draw) for a in modes if a != "phase"}
        report[regime] = dict(arms=table, versus=diffs)
    report.update(
        pages=len(pages),
        leaves=leaves,
        undefined=sum(p["supplied_lines"] == 0 for p in pages),
        axis=sum(p["actual_vertical"] == p["chosen_vertical"] for p in pages),
        legacy_axis=sum(p["actual_vertical"] == p["legacy_vertical"] for p in pages),
        median_ms={k: float(np.median([p["ms"][k] for p in pages])) for k in pages[0]["ms"]},
    )
    return report


def gate(report, regime):
    return all(
        report[g + "/test"][regime]["versus"][arm]["positive"]
        for g in ("ayto", "omt")
        for arm in ("rate", "projection")
    )


def run(pin):
    start = time.perf_counter()
    check(not RESULT.exists() and not PAGES.exists(), "grade exists")
    freeze = check_seal(pin)
    scores = []
    groups = defaultdict(list)
    with ZipFile(ARCHIVE) as z:
        for i, (meta, ref, out) in enumerate(
            zip(
                unpack(L / "sources.jsonl.gz"),
                unpack(L / "targets.jsonl.gz"),
                unpack(PRIVATE),
                strict=True,
            )
        ):
            rgba = page_rgba(meta, z)
            check(digest(rgba.tobytes()) == out["complete"]["input"], "raw input")
            verify(out["complete"]["trace"], out["complete"]["pred"], rgba)
            verify(out["guided"]["trace"], out["guided"]["test"], rgba)
            s = page_record(meta, ref, out)
            scores.append(s)
            code = s["book"] + "/" + s["part"]
            groups[code].append(s)
            if s["effect"] != "original":
                groups[code + "/" + s["effect"]].append(s)
            if i % 20 == 0:
                print(i, code, flush=True)
    check(len(scores) == freeze["pages"], "missing page")
    pack(PAGES, scores)
    report = {k: group(v) for k, v in sorted(groups.items())}
    decision = {k: gate(report, k) for k in ("auto", "line")}
    write(
        RESULT,
        dict(
            freeze=sha(FROZEN),
            model=sha(FIT),
            pages=sha(PAGES),
            n=len(scores),
            groups=report,
            criterion=decision,
            seed=SEED,
            draws=DRAWS,
            wall_s=time.perf_counter() - start,
        ),
    )
    print(sha(RESULT), decision)


if __name__ == "__main__":
    run(sys.argv[1])
