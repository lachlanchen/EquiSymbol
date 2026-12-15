"""Open development relevance only after all three models and a separate pixel replay."""

from collections import Counter
from pathlib import Path
from time import perf_counter
import sys
from zipfile import ZipFile
import numpy as np

from research import check_ilm_evidence as audit
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

run = audit.run
data = run.data
OUT = data.HOME / "result.json"
PRIVATE = data.LOCAL / "votes.gz"
REPS = 10000
KEYS = (*run.METHODS, "free", "containing")
NAMES = [*run.STATIC, *(a + "." + k for a in run.ARMS for k in KEYS)]


def admitted(pin, check):
    if not __debug__ or sha(audit.OUT) != check or read(audit.OUT)["freeze"] != pin:
        raise ValueError("Need the complete dual verification")
    att = read(audit.OUT)
    assert att["code"] == sha(Path(audit.__file__)) and att["independent"] == sha(
        Path(audit.check.__file__)
    )
    assert att["totals"]["free"] == 8886 and att["totals"]["region_returns"] == 3492
    return run.sealed(pin)


def accepted():
    roster = data.records()
    answers = {k: [] for k in roster}
    with ZipFile(data.RAW) as z, z.open(data.TAB) as f:
        next(f)
        for line in f:
            uid, q, doc, t, sid, s, r = line.decode("utf8").rstrip("\r\n").split("\t")
            a, b, c, opts = roster[uid]
            assert (q, doc, t, s) == (a, b, c, opts[sid]) and r in ("0", "1")
            assert sid == list(opts)[len(answers[uid])]
            answers[uid].append(int(r))
    for key, (_, _, _, candidates) in roster.items():
        assert len(answers[key]) == len(candidates)
        yield answers[key], data.combine(candidates.values())[1]


def wiki(r, scores):
    # A failure receives zero for every arm, including every layout baseline.
    bounds = r["bounds"]
    gold = [j for j, x in enumerate(scores) if x == 1]
    lengths = [bounds[i][1] - bounds[i][0] for i in gold]
    useful = bool(gold)
    active = r["status"] == "ok"
    points = {}

    def metric(order):
        rank = next((i + 1 for i, k in enumerate(order) if scores[k]), 0)
        return int(rank == 1), 1.0 / rank if rank else 0.0

    for name in run.STATIC:
        points[name] = metric(r["ranks"][name]) if active else (0, 0.0)
    for arm in run.ARMS:
        if not active:
            points.update({arm + "." + k: (0, 0.0) for k in KEYS})
            continue
        y = r["arms"][arm]
        for name in run.METHODS:
            points[arm + "." + name] = metric(y["ranks"][name])
        full = y["tape"]["question"]
        match = full["containing"]
        inside = match is not None and scores[match] == 1
        j = full["free"]
        free = inside and [j["left"], j["right"]] == list(bounds[match])
        points[arm + ".free"] = (int(free), None)
        points[arm + ".containing"] = (int(inside), None)
    for name in NAMES:
        if name.endswith((".free", ".containing")):
            points[name] = (points[name][0], None)
    assert list(points) == NAMES
    return dict(
        index=r["index"],
        doc=r["doc"],
        rendered=active,
        overlap=bool(r["overlap"]),
        gold=len(gold),
        long=useful and min(lengths) > 96,
        points=points,
    )


def intervals(rows, pairs):
    # Sample documents, then add up all their questions, including repeated topics.
    keys = sorted({r["doc"] for r in rows})
    unique = [k for k in dict.fromkeys(t for x in pairs for t in x)]
    table = np.zeros((len(keys), len(unique) + 1), np.int64)
    for row in rows:
        table[keys.index(row["doc"])] += [1, *(row["points"][k][0] for k in unique)]
    rng = np.random.Generator(np.random.PCG64(data.SEED))
    draws = rng.integers(len(keys), size=(REPS, len(keys)))
    sims = np.empty((REPS, len(unique)))
    for i in range(0, REPS, 100):
        take = table[draws[i : i + 100]].sum(1)
        sims[i : i + 100] = take[:, 1:] / take[:, :1]
    result = {}
    for a, b in pairs:
        diff = [p["points"][a][0] - p["points"][b][0] for p in rows]
        left, right = np.quantile(sims[:, unique.index(a)] - sims[:, unique.index(b)], (0.025, 0.975))
        result[a + " - " + b] = dict(
            gain=diff.count(1),
            loss=diff.count(-1),
            difference=sum(diff) / len(diff),
            interval=[float(left), float(right)],
        )
    return result


def summary(rows):
    if not rows:
        return dict(n=0)
    table = {}
    for key in NAMES:
        votes = [r["points"][key] for r in rows]
        table[key] = dict(
            correct=sum(v for v, _ in votes),
            mrr=sum(m for _, m in votes) / len(rows) if votes[0][1] is not None else None,
        )
    return dict(
        n=len(rows),
        documents=len({r["doc"] for r in rows}),
        responded=sum(r["rendered"] for r in rows),
        judgments=table,
        comparisons=intervals(rows, [("long.mass", other) for other in NAMES if other != "long.mass"]),
    )


def xquad(samples):
    from radial.stream_shaping import Shaper

    pagebook = run.reference.pages
    info = pagebook.enrolled(run.reference.XQUAD)
    brush = Shaper()
    for lang in pagebook.LANGS:
        refs = audit.check.other.references(info["sides"][lang], lang, brush)
        for r, ref in zip(samples[lang], refs, strict=True):
            assert (r["index"], r["question"], r["page"]) == (ref["index"], ref["query"], ref["small"])
            true = ref["all_widths"]
            assert true
            points = {}
            widths = {}
            for k, y in r["arms"].items():
                f = y["free"]
                hit = (f["left"], f["right"], f["picture"]) in {tuple(v) for v in true}
                points[k] = [int(hit), None]
                widths[k] = f["right"] - f["left"]
            yield dict(
                index=r["index"],
                lang=lang,
                doc=ref["doc"],
                points=points,
                widths=widths,
                long=min(j - i for i, j, _ in true) > 96,
            )


def retention(items):
    groups = dict(
        en=[r for r in items if r["lang"] == "en"],
        zh=[r for r in items if r["lang"] == "zh"],
        long=[r for r in items if r["long"]],
    )
    assert len(groups["long"]) == 13
    output = {}
    for k, s in groups.items():
        output[k] = dict(
            n=len(s),
            correct={arm: sum(r["points"][arm][0] for r in s) for arm in run.ARMS},
            over96={arm: sum(r["widths"][arm] > 96 for r in s) for arm in run.ARMS},
        )
        if k != "long":
            assert len(s) == 1190
            output[k]["diff"] = intervals(
                s, [("long", "parent"), ("short", "parent"), ("long", "short")]
            )
    keep = output["long"]["correct"]["long"] >= 1 and all(
        output[k]["diff"]["long - parent"]["difference"] >= -0.03 for k in ("en", "zh")
    )
    return output, keep


def main(pin, check):
    start = perf_counter()
    cg = cpu()
    if OUT.exists() or PRIVATE.exists():
        raise FileExistsError(OUT)
    meta = admitted(pin, check)
    samples = {k: [] for k in ("wiki", "en", "zh")}
    for r in load_rows(run.PATH / run.FILES[1], meta["files"][run.FILES[1]]):
        samples[r["section"]].append(r)
    cases = []
    # Original input flag is independent of the per-candidate glyph-overlap ranking.
    for r, (ratings, boxes), (src, _, _) in zip(
        samples["wiki"], accepted(), data.inputs(meta["source"]), strict=True
    ):
        assert (r["index"], r["doc"]) == (src["index"], src["doc"])
        assert r["bounds"] == src["bounds"] == [list(x) for x in boxes]
        cases.append(wiki({**r, "overlap": src["overlap"]}, ratings))
    assert sum(int(r["overlap"]) for r in cases) == 4
    qualified = [r for r in cases if r["gold"]]
    screened = [r for r in qualified if not r["overlap"]]
    tables = dict(
        answerable=summary(qualified),
        only_long=summary([r for r in qualified if r["long"]]),
        ordinary=summary([r for r in qualified if not r["long"]]),
        screened=summary(screened),
        all=summary(cases),
    )
    contrasts = tables["answerable"]["comparisons"]
    checks = {
        k: contrasts["long.mass - " + k]["interval"][0] > 0
        for k in ("short.mass", "long.erased", "first")
    }
    additional = list(xquad(samples))
    prior, retain = retention(additional)
    save_rows(
        PRIVATE, [dict(r, test="wiki") for r in cases] + [dict(r, test="xquad") for r in additional]
    )
    write(
        OUT,
        dict(
            freeze=pin,
            audit=check,
            ledger=sha(PRIVATE),
            code=sha(Path(__file__)),
            refs=sha(Path(audit.check.other.__file__)),
            seed=data.SEED,
            reps=REPS,
            histogram=Counter(str(r["gold"]) for r in cases),
            wiki=tables,
            checks=checks,
            passed=all(checks.values()),
            xquad=prior,
            keep=retain,
            cost=receipt(cg, start),
        ),
    )
    print(sha(OUT), checks, retain)


if __name__ == "__main__":
    main(*sys.argv[1:])
