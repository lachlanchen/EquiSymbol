"""Reconstruct all grades from original label rows, rankings and unwrapped coordinate packets."""

from collections import Counter
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import sys
import math
import numpy as np

from research import emit_ilm_evidence as run, check_stream_horizon as expert
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

data = run.data
OUT = data.HOME / "recount.json"


def paired(rows, plans):
    keys = list(rows[0][1])
    docs = sorted({d for d, _ in rows})
    sums = np.zeros((len(docs), len(keys) + 1), dtype=np.int64)
    for d, hits in rows:
        sums[docs.index(d)] += np.array([1, *(int(hits[k]) for k in keys)])
    n = len(docs)
    rng = np.random.Generator(np.random.PCG64(604219))
    a = rng.integers(0, n, size=(10000, n))
    totals = (
        np.bincount((a + n * np.arange(10000)[:, None]).ravel(), minlength=10000 * n).reshape(10000, n)
        @ sums
    )
    drift = 0.0
    for contrast, expected in plans.items():
        u, v = contrast.split(" - ")
        delta = np.array([int(g[u]) - int(g[v]) for d, g in rows])
        assert (delta == 1).sum() == expected["gain"] and (delta == -1).sum() == expected["loss"]
        bs = (totals[:, 1 + keys.index(u)] - totals[:, 1 + keys.index(v)]) / totals[:, 0]
        drift = max(
            drift,
            abs(delta.mean() - expected["difference"]),
            np.max(np.abs(np.percentile(bs, [2.5, 97.5]) - expected["interval"])),
        )
    return float(drift)


def labels():
    assert sha(data.RAW) == data.WIKI
    out = {}
    with ZipFile(data.RAW) as z:
        lines = z.read(data.TAB).decode("utf-8-sig").split("\n")[1:]
        for line in lines:
            if not line:
                continue
            k, _, doc, _, sid, sentence, label = line.rstrip("\r").split("\t")
            rows = out.setdefault(k, [])
            rows.append((doc, sid, len(sentence), int(label)))
    return list(out.values())


def rerank(meta, report, rows):
    groups = {k: [] for k in report["wiki"]}
    hist = Counter()
    named = {}
    unique = Counter()
    flags = load_rows(data.BANK / "exam.gz", read(data.META)["files"]["exam.gz"])
    for i, (options, item, src) in enumerate(zip(labels(), rows, flags, strict=True)):
        assert item["index"] == src["index"] == i
        true = set()
        loc = []
        offset = 0
        for j, (doc, sid, n, gold) in enumerate(options):
            assert named.setdefault(doc, len(named)) == item["doc"] == src["doc"]
            loc.append((offset, offset + n))
            if gold:
                true.add(j)
            offset += n + 1
        assert loc == list(map(tuple, item["bounds"]))
        hist[str(len(true))] += 1
        entries = {}
        if src["status"] == "ok":
            ranks = dict(item["ranks"])
            for arm, reply in item["arms"].items():
                ranks.update({arm + "." + rule: v for rule, v in reply["ranks"].items()})
                span = expert.decode(reply["tape"]["question"]["free"]["packet"])
                entries[arm + ".free"] = float(any(span == loc[t] for t in true)), None
                entries[arm + ".containing"] = (
                    float(any(loc[t][0] <= span[0] and span[1] <= loc[t][1] for t in true)),
                    None,
                )
                if true:
                    choice = reply["ranks"]["mass"][0]
                    blind = reply["ranks"]["erased"][0]
                    unique[arm + "_same_erased"] += int(choice == blind)
                    unique[arm + "_first"] += int(choice == 0)
            for k, order in ranks.items():
                assert sorted(order) == list(range(len(loc)))
                entries[k] = (
                    float(order[0] in true),
                    max([1.0 / (1 + order.index(g)) for g in true], default=0.0),
                )
        else:
            entries = {
                k: (0.0, None if v["mrr"] is None else 0.0)
                for k, v in report["wiki"]["all"]["judgments"].items()
            }
        record = (item["doc"], entries, src["status"] == "ok")
        groups["all"].append(record)
        if true:
            groups["answerable"].append(record)
            if not src["overlap"]:
                groups["screened"].append(record)
            groups["ordinary" if any(options[t][2] <= 96 for t in true) else "only_long"].append(record)
    assert hist == report["histogram"]
    drift = 0.0
    count = 0
    for key, panel in groups.items():
        p = report["wiki"][key]
        assert (
            len(panel) == p["n"]
            and len(set(t[0] for t in panel)) == p["documents"]
            and sum(t[2] for t in panel) == p["responded"]
        )
        for k, v in p["judgments"].items():
            assert sum(t[1][k][0] for t in panel) == v["correct"]
            if v["mrr"] is not None:
                drift = max(drift, abs(v["mrr"] - math.fsum(t[1][k][1] for t in panel) / len(panel)))
        drift = max(
            drift,
            paired([(d, {k: v[0] for k, v in hits.items()}) for d, hits, _ in panel], p["comparisons"]),
        )
        count += len(p["comparisons"])
    return drift, count, unique


def confirm_xquad(rows, train):
    docs = run.reference.pages
    info = docs.enrolled(run.reference.XQUAD)
    retained = []
    e = 0.0
    checks = 0
    for lang, r in rows.items():
        refs = load_rows(
            docs.PRIVATE / lang / "references.gz", info["sides"][lang]["files"]["references.gz"]
        )
        tally = Counter()
        extended = Counter()
        answers = []
        for item, target in zip(r, refs, strict=True):
            assert item["index"] == target["index"]
            accept = {(i, j) for i, j, h in target["all_widths"]}
            flag = min(j - i for i, j in accept) > 96
            points = {}
            for k, x in item["arms"].items():
                span = expert.decode(x["free"]["packet"])
                points[k] = int(span in accept)
                tally[k] += points[k]
                extended[k] += span[1] - span[0] > 96
                if flag:
                    retained.append((k, points[k], span[1] - span[0]))
            answers.append((target["doc"], points))
        use = train[lang]
        assert (
            len(r) == use["n"]
            and tally == Counter(use["correct"])
            and extended == Counter(use["over96"])
        )
        checks += len(use["diff"])
        e = max(e, paired(answers, use["diff"]))
    for arm in run.ARMS:
        only = [(h, w) for k, h, w in retained if k == arm]
        assert sum(h for h, w in only) == train["long"]["correct"][arm]
        assert len(only) == 13 and sum(w > 96 for h, w in only) == train["long"]["over96"][arm]
    return e, checks


def main(pin):
    start = perf_counter()
    cg = cpu()
    p = data.HOME / "result.json"
    assert __debug__ and sha(p) == pin and not OUT.exists()
    doc = read(p)
    assert sha(data.HOME / "audit.json") == doc["audit"]
    meta = run.sealed(doc["freeze"])
    samples = {k: [] for k in ("wiki", "en", "zh")}
    for r in load_rows(run.PATH / run.FILES[1], meta["files"][run.FILES[1]]):
        samples[r["section"]].append(r)
    u, n, same = rerank(meta, doc, samples.pop("wiki"))
    v, m = confirm_xquad(samples, doc["xquad"])
    assert max(u, v) < 1e-12
    write(
        OUT,
        dict(
            code=sha(Path(__file__)),
            scores=pin,
            free=meta["totals"]["free"],
            wiki=296,
            xquad=2380,
            arms=3,
            intervals=n + m,
            drift=max(u, v),
            among_124=same,
            cost=receipt(cg, start),
        ),
    )
    print(sha(OUT), same, max(u, v))


if __name__ == "__main__":
    main(*sys.argv[1:])
