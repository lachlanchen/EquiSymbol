"""Rebuild WikiQA grades from the publisher's labels and original candidate scores."""

from collections import defaultdict
import csv
from io import TextIOWrapper
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from research import grade_ilm_lines as grade
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

data = grade.data
output = data.HOME / "recount.json"
ARMS = ("ordered", "single", "layout", "blank", "reverse", "first", "backwards", "backwards_single")
CONTRASTS = (
    ("ordered", "single"),
    ("ordered", "layout"),
    ("ordered", "first"),
    ("ordered", "blank"),
    ("ordered", "reverse"),
    ("backwards", "backwards_single"),
)


def raw(name):
    assert sha(data.original.RAW) == data.original.WIKI
    docs = {}
    answers = defaultdict(list)
    with ZipFile(data.original.RAW) as z, z.open(name) as file:
        rows = csv.DictReader(
            TextIOWrapper(file, encoding="utf-8-sig"), delimiter="\t", quoting=csv.QUOTE_NONE
        )
        for x in rows:
            uid = x["QuestionID"]
            doc = x["DocumentID"]
            assert docs.setdefault(uid, doc) == doc and x["Label"] in {"0", "1"}
            answers[uid].append((len(x["Sentence"]), int(x["Label"])))
    return docs, answers


def verify(part, freeze, ledger, archive):
    docs, answers = raw(data.original.TAB if part == "repeated" else data.TRANSFER)
    bins = {}
    name = part + ".gz"
    source = load_rows(data.SOURCE / name, archive["files"][name])
    emitted = load_rows(grade.emit.DEST / name, freeze["files"][name])
    stats = defaultdict(list)
    observed = set()
    long_docs = set()
    relevant = set()
    for i, (s, r) in enumerate(zip(source, emitted, strict=True)):
        uid = s["uid"]
        assert uid not in observed
        observed.add(uid)
        group = bins.setdefault(docs[uid], len(bins))
        bounds = []
        start = 0
        lengths = []
        for width, y in answers[uid]:
            end = start + width
            bounds.append([start, end])
            start = end + 1
            if y:
                lengths.append(width)
        assert s["bounds"] == r["bounds"] == bounds and s["index"] == r["index"] == i
        assert s["doc"] == r["doc"] == group
        long = bool(lengths and min(lengths) > 96)
        visible = s["status"] == "ok"
        assert visible == (r["arms"] is not None)
        saved = next(ledger)
        assert {k: v for k, v in saved.items() if k != "arms"} == dict(
            part=part, index=i, doc=group, rendered=visible, gold=len(lengths), long=long
        )
        vals = []
        for method in ARMS:
            width, j, first, hit = None, None, None, 0
            if visible:
                prediction = r["arms"][method]
                scores = prediction["scores"]
                sign = -1 if method.startswith("backwards") else 1
                assert len(scores) == len(bounds) and all(np.isfinite(scores))
                order = sorted(range(len(bounds)), key=lambda k: (-scores[k], sign * k))
                j = order[0]
                assert (
                    order == prediction["order"]
                    and [prediction["start"], prediction["end"]] == bounds[j]
                )
                width, hit = answers[uid][j]
                if lengths:
                    first = min(order.index(k) + 1 for k, (_, y) in enumerate(answers[uid]) if y)
            rr = 0 if first is None else 1 / first
            assert saved["arms"][method] == dict(width=width, position=j, hit=hit, rank=first, rr=rr)
            vals.append((hit, rr, j))
        if lengths:
            stats[group].append((visible, long, vals))
            relevant.add(group)
            if long:
                long_docs.add(group)
    return (
        stats,
        len(observed),
        dict(
            archive=len(docs),
            enrolled=len(observed),
            documents=len(bins),
            answerable_documents=len(relevant),
            long_documents=len(long_docs),
        ),
    )


def compare(stats, expected):
    rows = [u for g in sorted(stats) for u in stats[g]]
    n = len(stats)
    assert n == expected["documents"] and len(rows) == expected["valid"]
    assert sum(vis for vis, _, _ in rows) == expected["available"]
    assert sum(long for _, long, _ in rows) == expected["long"]
    drift = 0.0
    for i, k in enumerate(ARMS):
        by = expected["totals"][k]
        assert sum(u[i][0] for _, _, u in rows) == by["hits"]
        assert sum(u[i][2] == 0 for _, _, u in rows) == by["first"]
        assert sum(u[i][2] != u[0][2] for _, _, u in rows) == by["changed"]
        assert sum(u[i][0] for _, long, u in rows if long) == by["long"]
        gap = abs(float(np.mean([u[i][1] for _, _, u in rows])) - by["mrr"])
        assert gap < 1e-12
        drift = max(drift, gap)
    contributions = []
    results = []
    for a, b in CONTRASTS:
        left, right = ARMS.index(a), ARMS.index(b)
        dd = [z[left][0] - z[right][0] for _, _, z in rows]
        score = expected["paired"][a + "-" + b]
        assert score["gained"] == dd.count(1) and score["lost"] == dd.count(-1)
        assert sum(dd) / len(dd) == score["mean"]
        contributions.append(
            [sum(z[left][0] - z[right][0] for _, _, z in stats[d]) for d in sorted(stats)]
        )
        results.append([score["lower"], score["upper"]])
    num = np.array(contributions, np.int64).T
    den = np.array([len(stats[d]) for d in sorted(stats)], np.int64)
    rng = np.random.Generator(np.random.PCG64(604221))
    samples = np.empty((10_000, len(CONTRASTS)))
    for k in range(0, 10_000, 100):
        ids = rng.integers(n, size=(100, n))
        w = np.bincount((ids + n * np.arange(100)[:, None]).ravel(), minlength=n * 100).reshape(100, n)
        samples[k : k + 100] = (w @ num) / (w @ den)[:, None]
    bounds = np.quantile(samples, [0.025, 0.975], axis=0).T
    gap = float(np.max(np.abs(bounds - np.array(results))))
    assert gap < 1e-12
    size = len(rows) >= 200 and n >= 150
    passed = bool(size and (bounds[:-1, 0] > 0).all() and num[:, -1].sum() >= 0)
    assert expected["qualified"] == size and expected["met"] == passed
    return dict(max_mrr_drift=drift, max_interval_drift=gap, intervals=len(CONTRASTS), pass_all=passed)


def main(pin):
    t = perf_counter()
    cpu_root = cpu()
    if not __debug__ or sha(grade.RESULT) != pin or output.exists():
        raise ValueError("Original aggregate digest required, recount once")
    res = read(grade.RESULT)
    assert sha(Path(grade.__file__)) == res["source"] and (res["seed"], res["draws"]) == (604221, 10000)
    release = grade.audit.checked(res["freeze"], res["audit"])
    archive = data.collected(release["bindings"]["data"])
    ledger = iter(load_rows(grade.DETAILS, res["ledger"]))
    checks = {}
    for part in ("repeated", "transfer"):
        scores, n, basic = verify(part, release, ledger, archive)
        expected = res["panels"][part]
        assert n == expected["requests"] == expected["valid"] + expected["unanswerable"]
        checks[part] = dict(**basic, **compare(scores, expected), records=len(ARMS) * n)
    assert next(ledger, None) is None and res["eligible"] == checks["transfer"]["pass_all"]
    cost = receipt(cpu_root, t)
    assert cost["swap_bytes"] == 0 and cost["seconds"] < 3600
    write(output, dict(source=sha(Path(__file__)), score=pin, checks=checks, cost=cost))
    print(sha(output), checks, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
