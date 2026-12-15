"""Pair relevance decisions by document after full physical verification."""

from time import perf_counter
from zipfile import ZipFile
from pathlib import Path
import sys
import numpy as np
from research import check_ilm_lines as audit
from research.stream_legend import sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

emit = audit.emit
data = audit.data
RESULT = data.HOME / "result.json"
DETAILS = data.LOCAL / "ledger.gz"
DRAWS = 10000
SEED = 604221
ARMS = emit.ARMS
DIFF = [("ordered", k) for k in ["single", "layout", "first", "blank", "reverse"]] + [
    ("backwards", "backwards_single")
]


def labels(part, sources):
    raw = data.original
    if sha(raw.RAW) != raw.WIKI:
        raise ValueError("Changed source archive")
    allref = {u: [] for u in sources}
    name = raw.TAB if part == "repeated" else data.TRANSFER
    with ZipFile(raw.RAW) as tab, tab.open(name) as f:
        next(f)
        for row in f:
            i, q, d, t, j, s, grade = row.rstrip(b"\r\n").decode("utf-8").split("\t")
            if i not in sources:
                continue
            q0, d0, t0, choices = sources[i]
            assert (
                (q, d, t) == (q0, d0, t0)
                and list(choices)[len(allref[i])] == j
                and s == choices[j]
                and grade in ("0", "1")
            )
            allref[i].append(int(grade))
    assert all(len(allref[u]) == len(v[-1]) for u, v in sources.items())
    return allref


def observations(freeze, part, sources):
    ref = labels(part, sources)
    groups = {}
    name = part + ".gz"
    for ix, ((uid, (_, d, _, options)), r) in enumerate(
        zip(sources.items(), load_rows(emit.DEST / name, freeze["files"][name]), strict=True)
    ):
        label = ref[uid]
        assert r["doc"] == groups.setdefault(d, len(groups)) and r["index"] == ix
        assert r["bounds"] == [list(k) for k in data.original.combine(options.values())[1]]
        widths = [b - a for (a, b), y in zip(r["bounds"], label, strict=True) if y]
        read = r["arms"] is not None
        cases = {}
        for a in ARMS:
            success = 0
            rr = 0.0
            rank = None
            width = None
            position = None
            if read:
                order = r["arms"][a]["order"]
                position = order[0]
                left, right = r["bounds"][position]
                width = right - left
                success = label[position]
                rank = next((k for k, j in enumerate(order, 1) if label[j]), None)
                if rank is not None:
                    rr = 1 / rank
            cases[a] = dict(hit=success, rank=rank, rr=rr, position=position, width=width)
        yield dict(
            part=part,
            doc=r["doc"],
            index=r["index"],
            rendered=read,
            gold=sum(label),
            long=bool(widths and min(widths) > 96),
            arms=cases,
        )


def paired(rows):
    articles = sorted(set(r["doc"] for r in rows))
    totals = np.zeros((len(articles), len(DIFF) + 1), np.int64)
    ids = {d: k for k, d in enumerate(articles)}
    dif = np.stack([[r["arms"][u]["hit"] - r["arms"][v]["hit"] for u, v in DIFF] for r in rows])
    for r, dd in zip(rows, dif, strict=True):
        k = ids[r["doc"]]
        totals[k, 0] += 1
        totals[k, 1:] += dd
    m = len(articles)
    rng = np.random.Generator(np.random.PCG64(SEED))
    boot = []
    for start in range(0, DRAWS, 100):
        ix = rng.integers(0, m, (100, m))
        agg = totals[ix].sum(axis=1)
        boot.append(agg[:, 1:] / agg[:, :1])
    lo, hi = np.percentile(np.vstack(boot), [2.5, 97.5], axis=0)
    return {
        u + "-" + v: dict(
            lower=float(lo[j]),
            upper=float(hi[j]),
            mean=float(dif[:, j].mean()),
            gained=int((dif[:, j] > 0).sum()),
            lost=int((dif[:, j] < 0).sum()),
        )
        for j, (u, v) in enumerate(DIFF)
    }


def summary(items):
    valid = [r for r in items if r["gold"]]
    docs = len({r["doc"] for r in valid})
    long = [r for r in valid if r["long"]]
    totals = {}
    for a in ARMS:
        scores = [x["arms"][a] for x in valid]
        totals[a] = dict(
            hits=sum(r["hit"] for r in scores),
            mrr=sum(r["rr"] for r in scores) / len(scores),
            long=sum(r["arms"][a]["hit"] for r in long),
            changed=sum(r["arms"][a]["position"] != r["arms"]["ordered"]["position"] for r in valid),
            first=sum(r["position"] == 0 for r in scores),
        )
    ci = paired(valid)
    qualified = len(valid) >= 200 and docs >= 150
    good = (
        qualified
        and all(ci[u + "-" + v]["lower"] > 0 for u, v in DIFF[:-1])
        and ci["backwards-backwards_single"]["mean"] >= 0
    )
    return dict(
        requests=len(items),
        valid=len(valid),
        documents=docs,
        unanswerable=len(items) - len(valid),
        available=sum(x["rendered"] for x in valid),
        long=len(long),
        totals=totals,
        paired=ci,
        qualified=qualified,
        met=good,
    )


def main(pin, verified):
    t = perf_counter()
    root = cpu()
    assert not RESULT.exists() and not DETAILS.exists()
    release = audit.checked(pin, verified)
    repeated, extra = data.source_lists()
    transfer, _ = data.partition(repeated, extra)
    rows = []
    metrics = {}
    for label, src in zip(data.SETS, (repeated, transfer), strict=True):
        cases = list(observations(release, label, src))
        metrics[label] = summary(cases)
        rows.extend(cases)
    saved = save_rows(DETAILS, rows)
    assert list(load_rows(DETAILS, saved)) == rows
    cost = receipt(root, t)
    assert cost["seconds"] < 3600 and cost["swap_bytes"] == 0
    write(
        RESULT,
        dict(
            freeze=pin,
            audit=verified,
            source=sha(Path(__file__)),
            seed=SEED,
            draws=DRAWS,
            panels=metrics,
            ledger=saved,
            eligible=metrics["transfer"]["met"],
            cost=cost,
        ),
    )
    print(sha(RESULT), metrics["transfer"]["met"], cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
