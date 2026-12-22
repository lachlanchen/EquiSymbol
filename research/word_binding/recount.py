"""Independent recount of location, freely read strings and photo intervals."""

import math
import sys
import unicodedata

import numpy as np

from research.glyph_reentry import recount as old

from . import result, seal, study as s
from .study import c


def text(q):
    seq = []
    for k in q["spell"]:
        if k == 37:
            return "".join(seq), True
        seq.append("0123456789abcdefghijklmnopqrstuvwxyz�"[k])
    return "".join(seq), False


def mark(a, ref):
    out, ended = text(a)
    exact = (
        " ".join(unicodedata.normalize("NFKC", out).casefold().split()) == ref["name"]
        and ended
    )
    overlap = old.ratio(a["box"], ref["box"])
    return dict(
        hit=2 * overlap >= 1,
        exact=exact,
        joint=exact and 2 * overlap >= 1,
        iou=overlap,
        finished=ended,
    )


def independently(item, ref, oldscore, names, seen):
    assert item["id"] == ref["id"] and item["rgb"] == ref["rgb"] == oldscore["image"]
    best = max(old.ratio(x, ref["box"]) for x in item["boxes"])
    results = {}
    for v in item["views"]:
        y = {k: mark(row, ref) for k, row in item["views"][v]["arms"].items()}
        if v in ("intact", "exchanged"):
            prior = oldscore["views"][v]
            for mode in ("distribution", "patch"):
                r = prior["spatial"][mode]
                y[mode] = dict(
                    hit=r["hit"],
                    iou=r["iou"],
                    exact=prior["exact"],
                    joint=r["joint"],
                    finished=prior["finished"],
                )
        results[v] = y
    n = len(ref["question"].split())
    same = item["queries"]["intact"]["count"] == n
    return dict(
        ordinal=ref["ordinal"],
        image=ref["rgb"],
        views=results,
        narrow=ref["name"] not in c.normalize(ref["question"]) and ref["legible"] >= 5,
        short=ref["grid"][0] * (ref["box"][3] - ref["box"][1]) < ref["size"][1],
        unseen=ref["name"] not in names,
        not_answer=ref["name"] not in seen,
        window_equal=same,
        window_different=not same,
        best=best,
    )


def paired(refs, items, control):
    by = {}
    for i, r in enumerate(refs):
        by.setdefault(r["image_id"], []).append(i)
    cases = []
    for rows in by.values():
        matches = (
            (i, j)
            for j in rows
            for i in rows
            if i < j
            and refs[i]["name"] != refs[j]["name"]
            and old.ratio(refs[i]["box"], refs[j]["box"]) == 0.0
        )
        pair = next(matches, None)
        if pair is not None:
            cases.append(pair)
    assert len(cases) == 159
    out = {}
    for k in s.MODES:

        def covered(i, j):
            v = items[i]["views"]["intact"]["arms"][k]
            return 2 * old.ratio(v["box"], refs[j]["box"]) >= 1

        out[k] = dict(
            own=sum(covered(i, i) and covered(j, j) for i, j in cases),
            reversed=sum(covered(i, j) and covered(j, i) for i, j in cases),
        )
    for k in ("patch", "distribution"):
        out[k] = control["pairs"]["choices"][k]
    return dict(n=len(cases), arms=out)


def summarise(block):
    n = len(block)
    if not n:
        return dict(n=0)
    summary = {}
    for view, arms in block[0]["views"].items():
        info = {}
        for k in arms:
            data = [r["views"][view][k] for r in block]
            info[k] = {
                field: sum(int(row[field]) for row in data)
                for field in ("hit", "joint", "finished", "exact")
            }
            info[k]["iou"] = np.mean([row["iou"] for row in data]).item()
        summary[view] = info
    return dict(
        n=n,
        photos=len(set(x["image"] for x in block)),
        views=summary,
        offered=sum(2 * x["best"] >= 1 for x in block),
        best=math.fsum(x["best"] for x in block) / n,
    )


def intervals(rows):
    photos = {}
    contrasts = {}
    for i, x in enumerate(rows):
        photos.setdefault(x["image"], []).append(i)
        for name in [*s.MODES[1:], "distribution", "patch", "erased", "exchanged"]:
            comp = (
                x["views"][name]["binding"]
                if name in ("erased", "exchanged")
                else x["views"]["intact"][name]
            )
            value = x["views"]["intact"]["binding"]
            for key in ("iou", "joint", "hit", "exact"):
                contrasts.setdefault(name + "_" + key, []).append(
                    float(value[key]) - float(comp[key])
                )
    sizes = np.array([len(g) for g in photos.values()])
    matrix = np.asarray(list(contrasts.values())).T
    pool = np.stack([matrix[ids].sum(0) for ids in photos.values()])
    all_trials = []
    rng = np.random.default_rng(1200448)
    for _ in range(100):
        ix = rng.integers(0, len(photos), (100, len(photos)))
        all_trials.append(pool[ix].sum(1) / sizes[ix].sum(1, keepdims=True))
    pct = np.quantile(np.vstack(all_trials), (0.025, 0.975), axis=0)
    return {
        k: dict(
            gains=sum(z > 0 for z in v),
            losses=sum(z < 0 for z in v),
            delta=math.fsum(v) / len(rows),
            low=float(pct[0, j]),
            high=float(pct[1, j]),
        )
        for j, (k, v) in enumerate(contrasts.items())
    }


def main(pin):
    t = s.begin("recount")
    r, b = s.read("result", pin)
    proof, key = result.seal.opened(c.read(s.path("seal"), r["seal"])["emit"])
    assert key.items() <= b.items()
    _, _, refs, answers, credit = result.access(r["seal"], r["previous"])
    prev = c.read(s.optics.path("recount"), r["previous"])
    originals = c.read(s.optics.path("result"), prev["result"])
    items = list(seal.records(proof))
    assigned, _, _ = result.source.roster(proof["source"])
    seen = {r["name"] for r in assigned}
    origin = result.glyphs
    initial = c.read(s.optics.path("source"), s.SOURCE)
    names = {
        r["text"] for r in c.consume(origin.KEYS, initial["files"][origin.KEYS.name])
    }
    assert len(names) == initial["roster"]["types"] and len(answers) == 1584
    rows = []
    peak = 0.0
    for item, ref, rec, z in zip(
        items, refs, credit, c.consume(s.W / result.LEDGER, r["ledger"]), strict=True
    ):
        row = independently(item, ref, rec, names, seen)
        peak = max(peak, old.compare(row, z))
        rows.append(row)
    p = paired(refs, items, originals)
    i = intervals(rows)
    lower = {k: v["low"] for k, v in i.items()}
    q = p["arms"]["binding"]
    depends = (
        min(lower[k + "_hit"] for k in ("blind", "erased", "exchanged")) > 0
        and q["own"] > q["reversed"]
    )
    passes = dict(
        question=depends,
        marginal=lower["mean_hit"] > 0,
        prediction=min(lower["selection_hit"], lower["shuffle_hit"]) > 0,
        beats_peak=lower["peak_hit"] > 0,
        beats_large=lower["large_hit"] > 0,
        carry=depends and lower["peak_hit"] > 0,
        within_three_points=lower["distribution_hit"] > -0.03,
    )
    groups = {
        k: summarise([z for z in rows if k == "all" or z[k]])
        for k in (
            "all",
            "narrow",
            "short",
            "unseen",
            "not_answer",
            "window_equal",
            "window_different",
        )
    }
    verify = dict(groups=groups, contrasts=i, pairs=p, decision=passes)
    peak = max(peak, old.compare(verify, {k: r[k] for k in verify}))
    assert len(rows) == 1584 and len(i) == 44
    b = b | s.bind(s.R / "recount.py", s.optics.R / "recount.py")
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        passed=True,
        rows=len(rows),
        decisions=len(rows) * 24,
        pairs=p["n"],
        intervals=len(i),
        max_drift=peak,
        decision=passes,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
