"""Paired external transfer, with position and extent reported separately."""

from __future__ import annotations
from collections import defaultdict, Counter
from contextlib import ExitStack
from hashlib import sha256
from time import perf_counter
import sys
import numpy as np

from research import check_external_drawing as audit
from research.ilm_biography_data import check, pack, unpack, sha, write

ARMS = audit.emission.ARMS
SEEDS = {"external": {"en": 606329, "zh": 606330}, "drop": {"en": 606331}}
METRICS = ("exact", "start", "width", "includes", "marginal", "single", "left_fixed", "right_fixed")


def outcomes(x, left, end, z):
    a, b = x["left"], x["right"]
    check(np.isfinite(z[left, end - left - 1]), "gold support")
    start = int(np.logaddexp.reduce(z.astype(np.float64), axis=1).argmax())
    single = int(z[:, 0].argmax())
    return dict(
        exact=a == left and b == end,
        start=a == left,
        width=b - a == end - left,
        includes=a <= left and b >= end,
        marginal=start == left,
        single=single == left,
        left_fixed=left + 1 + int(z[left].argmax()) == end,
        right_fixed=b == end,
    )


def score_rows(key, freeze, verified):
    data, report, root, answers = audit.verified(key, freeze, verified)
    source = data.checked(report["bindings"]["inputs"])
    docs = list(audit.records(data, source, "addresses.gz"))
    assigned = audit.records(data, source, "answers.gz")
    with ExitStack() as stack:
        files = {k: stack.enter_context((root / (k + ".logits")).open("rb")) for k in ARMS}
        for row, truth in zip(answers, assigned, strict=True):
            check(row["index"] == truth["index"], "answer order")
            left, end = truth["start"], truth["end"]
            page = docs[truth["group"]]
            fields = {k: truth[k] for k in ("index", "group", "mode", "turn", "lang", "slot", "blank")}
            scores = {}
            for k in ARMS:
                raw = files[k].read(row["sizes"][1] * 96 * 4)
                check(row["scores"][k] == sha256(raw).hexdigest(), "scores")
                z = np.frombuffer(raw, "<f4").reshape(-1, 96)
                ans = row["arms"][k]
                g = outcomes(ans, left, end, z)
                scores[k] = {**g, "left": ans["left"], "right": ans["right"], "sha": ans["sha256"]}
            yield {**fields, "cluster": page["cluster"], "scores": scores}
        check(all(not f.read(1) for f in files.values()), "all arrays")


def page_score(r, k):
    a = [row["scores"][k] for row in r]
    successes = sum(x["exact"] for x in a)
    groups = sum(x["exact"] and y["exact"] for x, y in zip(a[::2], a[1::2], strict=True))
    n = len(a)
    check(n in (2, 8) and all(r[i]["slot"] == i % 2 for i in range(n)), "page schedule")
    out = {m: sum(u[m] for u in a) for m in METRICS}
    out.update(
        length=sum(u["right"] - u["left"] for u in a),
        partial=sum(u["includes"] and not u["exact"] for u in a),
        same_address=sum(
            (x["left"], x["right"]) == (y["left"], y["right"])
            for x, y in zip(a[::2], a[1::2], strict=True)
        ),
        complete=int(n == successes),
        none=int(successes == 0),
        pairs=groups,
        all_marginal=int(out["marginal"] == n),
        all_single=int(out["single"] == n),
        all_start=int(out["start"] == n),
    )
    return out


def contrasts(values, clusters, seed):
    group, code = np.unique(clusters, return_inverse=True)
    ix = code.ravel()
    n = len(group)
    divisor = np.bincount(ix)
    sums = np.zeros((n, values.shape[1]))
    np.add.at(sums, ix, values)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = []
    for _ in range(20):
        j = rng.integers(n, size=(500, n))
        weights = np.bincount((j + np.arange(500)[:, None] * n).ravel(), minlength=500 * n).reshape(
            500, n
        )
        draws.append((weights @ sums) / (weights @ divisor)[:, None])
    return np.column_stack([values.mean(0), np.percentile(np.vstack(draws), [2.5, 97.5], axis=0).T])


def summarize(rows, seed):
    pages = defaultdict(list)
    for x in rows:
        pages[x["group"]].append(x)
    trials = defaultdict(list)
    clusters = []
    switches = Counter()
    for page in pages.values():
        check(len(page) == 18 and len({x["cluster"] for x in page}) == 1, "single family")
        clusters.append(page[0]["cluster"])
        real = [x for x in page if x["mode"] == "four" and not x["blank"]]
        erased = [x for x in page if x["blank"]]
        old = [x for x in page if x["mode"] == "original"]
        check(len(old) == 2 and len(real) == len(erased) == 8, "endpoints")
        for k in ARMS:
            for v, r in (("pictures", real), ("text", old), ("erased", erased)):
                trials[v, k].append(page_score(r, k))
            switches[k] += sum(
                x["scores"][k]["sha"] != y["scores"][k]["sha"] for x, y in zip(real, erased, strict=True)
            )
    total = {}
    for (label, k), sample in trials.items():
        n = len(sample) * (2 if label == "text" else 8)
        v = {m: sum(y[m] for y in sample) for m in sample[0]}
        if label == "text":
            for m in ("single", "all_single", "all_marginal"):
                v.pop(m)
        total.setdefault(label, {})[k] = dict(questions=n, **v)

    def vector(v, k, metric):
        return np.asarray([r[metric] for r in trials[v, k]], dtype=np.float64)

    diffs = {}
    for primary, control in [
        ("worst", "mean"),
        ("worst", "repeat"),
        ("worst", "shift"),
        ("mean", "repeat"),
    ]:
        for metric in ("complete", "exact", "all_single", "all_marginal", "all_start"):
            scale = 8 if metric == "exact" else 1
            diffs[primary + "-" + control + "/" + metric] = (
                vector("pictures", primary, metric) - vector("pictures", control, metric)
            ) / scale
        diffs[primary + "-" + control + "/text"] = (
            vector("text", primary, "exact") - vector("text", control, "exact")
        ) / 2
    for k in ARMS:
        diffs[k + "-erased/complete"] = vector("pictures", k, "complete") - vector(
            "erased", k, "complete"
        )
    width = contrasts(np.column_stack(list(diffs.values())), clusters, seed)
    enough = len(pages) >= 24 and len(set(clusters)) > 1
    compare = {
        name: dict(
            gain_pages=int((delta > 0).sum()),
            loss_pages=int((delta < 0).sum()),
            delta=float(vals[0]),
            lower=float(vals[1]) if enough else None,
            upper=float(vals[2]) if enough else None,
        )
        for (name, delta), vals in zip(diffs.items(), width, strict=True)
    }
    success = enough and all(
        compare["worst-" + k + "/complete"]["lower"] > 0 for k in ("repeat", "mean", "erased")
    )
    retain = enough and compare["worst-repeat/text"]["lower"] > -0.03
    return dict(
        pages=len(pages),
        clusters=len(set(clusters)),
        seed=seed,
        metrics=total,
        effect=dict(switches),
        paired=compare,
        qualified=enough,
        advantage=success,
        retained=retain,
        eligible=bool(success and retain),
    )


def main(key, pin, verified):
    t = perf_counter()
    owner = audit.prev.cpu()
    data = audit.emission.SESSIONS[key]
    path = data.PUBLIC / "result.json"
    table = data.PRIVATE / "grades.gz"
    check(not path.exists() and not table.exists(), "new assessment")
    rows = list(score_rows(key, pin, verified))
    panels = {
        k: summarize([r for r in rows if r["lang"] == k], s)
        for k, s in SEEDS[key].items()
        if any(r["lang"] == k for r in rows)
    }
    pack(table, rows)
    check(
        list(unpack(table)) == rows and len(rows) == 18 * sum(r["pages"] for r in panels.values()),
        "all outcomes",
    )
    cost = audit.prev.receipt(owner, t)
    check(cost["seconds"] < 5400 and not cost["swap_bytes"], "cost")
    write(
        path,
        dict(
            freeze=pin,
            check=verified,
            code=sha(__file__),
            metrics=sha(table),
            draws=10000,
            by_language=panels,
            cost=cost,
        ),
    )
    print(sha(path), {k: r["eligible"] for k, r in panels.items()}, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
