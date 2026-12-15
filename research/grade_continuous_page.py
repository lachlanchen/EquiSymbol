"""Article-level comparison of current and earlier readers on a common physical tape."""

from collections import defaultdict
from itertools import combinations
import sys
from time import perf_counter
import numpy as np
from research import check_continuous_page as seal, grade_stream_scroll as first
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha

run = seal.run
MODELS = run.VERSIONS
DETAIL = run.PRIVATE / "grades.gz"
RESULT = run.PUB / "result.json"
LABELS = "e320c078179fc5a193bc4f02914231f58a7a79d25824fbde6e7157abfaabb417"
SEED = 604209
REPS = 10000


def classify(site, wanted):
    x, y = site["hit"]
    if site["exact"]:
        return "exact"
    if not site["paragraph"]:
        return "other_paragraph"
    if any(a == x or b == y for a, b, _ in wanted):
        return "one_edge"
    if any(a < y and b > x for a, b, _ in wanted):
        return "overlap"
    return "separate"


def merge(labels, rows):
    ordered = {}
    for ref, row in zip(labels, rows, strict=True):
        assert all(ref[k] == row[k] for k in ("lang", "index", "view", "condition"))
        key = row["lang"], row["index"], row["view"]
        wanted = ref["all_widths"]
        q, p = row["sizes"]
        legal = [[i, j] for i, j, _ in wanted if j - i <= 96]
        if key not in ordered:
            assert row["condition"] == "intact"
            ordered[key] = dict(
                lang=key[0],
                index=key[1],
                view=key[2],
                id=ref["publisher"],
                doc=ref["doc"],
                passage=ref["paragraph"],
                sizes=[q, p],
                legal=legal,
                long=q + p > 960,
                beyond=bool(legal) and all(j > 960 - q for i, j in legal),
                high=bool(legal) and all(i >= 1024 for i, j in legal),
            )
        dest = ordered[key]
        assert dest["sizes"] == row["sizes"] and dest["legal"] == legal and row["condition"] not in dest
        answers = {}
        for name, entry in row["methods"].items():
            for policy, item in first.grade(ref, dict(sizes=[q, p], arms=entry["responses"])).items():
                answers[name + "." + policy] = dict(**item, kind=classify(item, wanted))
        dest[row["condition"]] = answers
    assert all({"intact", "erased"} <= r.keys() for r in ordered.values())
    return list(ordered.values())


def calculate(docs, values, comparisons, reps=REPS):
    """Equal weights on questions, bootstrap jointly over publisher articles."""
    ids = {}
    ix = np.array([ids.setdefault(d, len(ids)) for d in docs])
    n = len(ids)
    if not n:
        return dict(n=0)
    groups = np.bincount(ix)
    X = np.asarray(list(values.values()), dtype=np.int64).T
    assert len(X) == len(docs)
    per = np.zeros((n, X.shape[1]), dtype=np.int64)
    np.add.at(per, ix, X)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(reps, n))
    weights = np.bincount((draws + n * np.arange(reps)[:, None]).ravel(), minlength=n * reps).reshape(
        reps, n
    )
    scaled = (weights @ per) / (weights @ groups)[:, None]
    rates = {k: scaled[:, j] for j, k in enumerate(values)}
    intervals = {}
    for a, b in comparisons:
        u = np.asarray(values[a], int) - np.asarray(values[b], int)
        diff = rates[a] - rates[b]
        intervals[a + " - " + b] = dict(
            gain=int(sum(u == 1)),
            loss=int(sum(u == -1)),
            delta=float(u.mean()),
            ci=np.quantile(diff, [0.025, 0.975]).tolist(),
        )
    return dict(
        n=len(ix), articles=n, totals={k: int(sum(x)) for k, x in values.items()}, contrasts=intervals
    )


def keys():
    return [k + "." + arm for k in MODELS for arm in seal.ARMS]


PRIMARY = "together.aligned"
PARENT = "original.aligned"
COMPARE = [(PRIMARY, t) for t in keys() if t != PRIMARY]


def results(rows, reps=REPS):
    if not rows:
        return dict(n=0)
    values = {}
    detail = {}
    comparisons = list(COMPARE)
    for k in keys():
        real = [r["intact"][k] for r in rows]
        values[k] = [r["exact"] for r in real]
        detail[k] = {p: sum(r[p] for r in real) for p in ("paragraph", "ink", "other", "after", "high")}
        detail[k].update(
            {
                p: sum(r["kind"] == p for r in real)
                for p in ("exact", "one_edge", "overlap", "separate", "other_paragraph")
            }
        )
        blank = k + ".erased"
        values[blank] = [r["erased"][k]["exact"] for r in rows]
        comparisons.append((k, blank))
    table = calculate([r["doc"] for r in rows], values, comparisons, reps)
    return dict(**table, alignment=detail, admitted=sum(bool(r["legal"]) for r in rows))


def pairs(rows, reps=REPS):
    groups = defaultdict(list)
    for r in rows:
        if r["legal"]:
            groups[(r["doc"], r["passage"])].append(r)
    retained = []
    for group in groups.values():
        for a, b in combinations(group, 2):
            if all(i >= end or j <= k for i, j in a["legal"] for k, end in b["legal"]):
                retained.append((a, b))
                break
    return jointly(retained, reps)


def jointly(paired, reps=REPS):
    values = {
        k: [a["intact"][k]["exact"] and b["intact"][k]["exact"] for a, b in paired] for k in keys()
    }
    return calculate([a["doc"] for a, b in paired], values, COMPARE, reps)


def summarize(rows, reps=REPS):
    panels = {}
    for view in ("article", "paragraph"):
        sides = {}
        for lang in ("en", "zh"):
            rr = [r for r in rows if (r["lang"], r["view"]) == (lang, view)]
            sides[lang] = rr
            region = lang + "." + view
            panels[region] = results(rr, reps)
            panels[region + ".pairs"] = pairs(rr, reps)
            for g in ("long", "beyond", "high"):
                panels[region + "." + g] = results([r for r in rr if r[g]], reps)
        paired = list(zip(sides["en"], sides["zh"], strict=True))
        assert all(all(a[k] == b[k] for k in ("doc", "id", "passage", "index")) for a, b in paired)
        panels["both." + view] = jointly(paired, reps)
    gates = {}
    for k in ("zh", "both", "en"):
        report = panels[k + ".article"]["contrasts"]
        gates[k + ".over_parent"] = report[PRIMARY + " - " + PARENT]["ci"][0] > (
            -0.03 if k == "en" else 0
        )
        if k != "both":
            for v in ("together.prefix", PRIMARY + ".erased"):
                gates[k + ".over_" + v] = report[PRIMARY + " - " + v]["ci"][0] > 0
    return panels, gates


def main(pin, proof):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or RESULT.exists() or DETAIL.exists() or not proof or sha(seal.OUT) != proof:
        raise ValueError("Require a sealed and ungraded run")
    v = read(seal.OUT)
    assert v["freeze"] == pin and v["physical"] == 142800
    _, _, items = run.frozen(pin)
    assert sha(first.audit.CHECK) == LABELS
    labels = load_rows(first.audit.PRIVATE, read(first.audit.CHECK)["labels"])
    rows = merge(labels, items)
    assert len(rows) == 4760
    panels, gates = summarize(rows)
    earlier = read(first.RESULT)
    for side in ("en", "zh"):
        for view in ("article", "paragraph"):
            p = panels[side + "." + view]
            assert p["articles"] == 48 and p["n"] == 1190
            if v["exact_replay"]:
                old = earlier["panels"][side + "_" + view]
                for arm in seal.ARMS:
                    assert p["totals"]["original." + arm] == old["counts"][arm]["exact"]
    ledger = save_rows(DETAIL, rows)
    write(
        RESULT,
        dict(
            freeze=pin,
            verification=proof,
            prior_labels=LABELS,
            ledger=ledger,
            panels=panels,
            gates=gates,
            passed=all(gates.values()),
            cost=receipt(cg, start),
            reps=REPS,
            seed=SEED,
            code={f: sha(f) for f in ("research/grade_continuous_page.py", first.SCRIPT)},
        ),
    )
    print(sha(RESULT), gates, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
