"""Frozen word, geometric match, exact joint credit and measured cost."""

from __future__ import annotations
from collections import defaultdict, Counter
import math
import sys

import numpy as np
from research.glyph_reentry import result as old
from research.printed_address import result as former
from . import study as s, seal
from .study import c, prior, pages

SEED = 1200455
DRAWS = 10000
GROUPS = dict(all=1584, narrow=1159, short=608, new=247, exact=1296, wrong=288)
TESTS = dict(
    optical=("auxiliary", "edit", "spelling", "optical_exchanged", "map"),
    recheck=(
        "combined",
        "spelling",
        "log_spelling",
        "recheck_exchanged",
        "map",
        "optical",
        "log_auxiliary",
        "edit",
    ),
    combined=(
        "log_spelling",
        "optical",
        "spelling",
        "map",
        "log_auxiliary",
        "direct_spelling",
    ),
)
AXES = [
    (m, k, u)
    for m, controls in TESTS.items()
    for k in controls
    for u in ("hit", "joint")
] + [("full", "early", "ms"), ("grouped", "early", "ms"), ("grouped", "full", "ms")]


def access(pin):
    mark, b = s.read("seal", pin)
    assert mark["verified"] and mark["counts"]["questions"] == 1584
    score, sources = seal.closure(mark["score"])
    assert sources.items() <= b.items()
    prev, h = prior.read("recount", s.RECOUNT)
    assert prev["verified"]
    graded, links = prior.read("result", prev["result"])
    assert graded["seal"] == s.SEALED and graded["named"] == s.NAMED
    # This is the only entry into the earlier reference join.
    _, x, _, refs, answers, _, _ = old.access(s.SEALED, s.NAMED)
    prev_credits = list(c.consume(prior.W / old.LEDGER, graded["ledger"]))
    return b | h | links | x, list(s.records(score)), refs, answers, prev_credits, mark


def grade(row, ref, answer, previous):
    assert row["rgb"] == ref["rgb"] == previous["image"] == answer["rgb"]
    assert row["id"] == ref["id"] == answer["id"]
    assert row["ordinal"] == ref["ordinal"] == previous["ordinal"] == answer["ordinal"]
    assert row["packets"]["intact"] == answer["views"]["intact"]["packet"]
    original = answer["views"]["intact"]["record"]
    exact = (
        original["stop"] in c.STOP and pages.text(original["text"] or "") == ref["name"]
    )
    assert previous["views"]["intact"]["exact"] == exact
    outcomes = {}
    for k, idx in row["choices"].items():
        r = former.evaluate(row["outputs"][str(idx)], ref, exact)
        outcomes[k] = {u: r[u] for u in ("iou", "hit", "joint")}
        if k in ("map", "combined"):
            assert outcomes[k] == previous["views"]["intact"]["arms"][k]
    return dict(
        ordinal=row["ordinal"],
        image=ref["rgb"],
        exact=exact,
        wrong=not exact,
        narrow=previous["narrow"],
        short=previous["short"],
        new=previous["new"],
        outcomes=outcomes,
        ns=row["ns"],
        queries=len(row["trials"]["early"]["order"]),
    )


def aggregate(ledger):
    tables = {}
    for g, n in GROUPS.items():
        data = [v for v in ledger if g == "all" or v[g]]
        assert len(data) == n
        arms = {}
        correct = sum(v["exact"] for v in data)
        for key in s.CHOICES:
            ans = [v["outcomes"][key] for v in data]
            found = sum(a["hit"] for a in ans)
            joint = sum(a["joint"] for a in ans)
            arms[key] = dict(
                hit=found,
                joint=joint,
                wrong_spelling=found - joint,
                miss_given_exact=correct - joint,
                mean_iou=math.fsum(a["iou"] for a in ans) / n,
            )
        tables[g] = dict(
            n=n, photos=len(set(r["image"] for r in data)), exact=correct, arms=arms
        )
    a = tables["all"]
    assert a["photos"] == 1349 and a["exact"] == 1296
    assert [
        (a["arms"][k]["hit"], a["arms"][k]["joint"]) for k in ("map", "combined")
    ] == [(1279, 1106), (1316, 1190)]
    return tables


def pairs(data, refs, ledger):
    pairs = pages.pairs(refs)
    assert len(pairs) == 159
    both_exact = sum(ledger[i]["exact"] and ledger[j]["exact"] for i, j in pairs)
    score = {}
    for k in s.CHOICES:

        def valid(i, j, mode=k):
            rect = data[i]["outputs"][str(data[i]["choices"][mode])]
            return former.evaluate(rect, refs[j], False)["hit"]

        ok = [(i, j) for i, j in pairs if valid(i, i) and valid(j, j)]
        score[k] = dict(
            hit=len(ok),
            joint=sum(ledger[i]["exact"] and ledger[j]["exact"] for i, j in ok),
            exchanged=sum(valid(i, j) and valid(j, i) for i, j in pairs),
        )
    return dict(photos=len(pairs), both_exact=both_exact, arms=score)


def paired(rows, draws=DRAWS):
    groups = defaultdict(list)
    values = []
    for i, row in enumerate(rows):

        def value(m, k, u, r=row):
            if u == "ms":
                return (r["ns"][m] - r["ns"][k]) * 1.0e-6
            return int(r["outcomes"][m][u]) - int(r["outcomes"][k][u])

        values.append([value(*a) for a in AXES])
        groups[row["image"]].append(i)
    v = np.asarray(values, float)
    count = np.array([len(x) for x in groups.values()])
    n = len(count)
    totals = np.array([v[ix].sum(0) for ix in groups.values()])
    rng = np.random.Generator(np.random.PCG64(SEED))

    def batch(rows):
        ids = rng.integers(n, size=(rows, n))
        w = np.array([np.bincount(j, minlength=n) for j in ids], float)
        return (w @ totals) / (w @ count)[:, None]

    dist = np.vstack([batch(min(draws - start, 128)) for start in range(0, draws, 128)])
    lower, upper = np.quantile(dist, [0.025, 0.975], axis=0)
    return {
        "/".join(a): dict(
            delta=float(v[:, i].mean()),
            low=lower[i].item(),
            high=upper[i].item(),
            wins=int((v[:, i] > 0).sum()),
            losses=int((v[:, i] < 0).sum()),
        )
        for i, a in enumerate(AXES)
    }


def latency(records):
    def stats(x):
        return dict(
            total_s=math.fsum(x) / 1e9,
            mean_ms=math.fsum(x) / len(x) / 1e6,
            median_ms=float(np.median(x) / 1e6),
            p95_ms=float(np.percentile(x, 95) / 1e6),
        )

    times = {k: stats([r["ns"][k] for r in records]) for k in records[0]["ns"]}
    return times


def usage(data):
    cases = Counter(r["cases"] for r in data)
    requested = Counter(len(r["trials"]["early"]["order"]) for r in data)
    actual = sum(len(r["trials"]["early"]["order"]) if r["cases"] else 0 for r in data)
    sites = sum(len(r["readings"]) for r in data)
    return dict(
        empty=sum(r["empty"] for r in data),
        unsupported=cases[0],
        unsupported_exchanged=sum(not r["exchanged_cases"] for r in data),
        cases={str(k): v for k, v in sorted(cases.items())},
        proposed=sites,
        ocr_end=sum(x["end"] for r in data for x in r["readings"]),
        early_prefixes={str(k): v for k, v in sorted(requested.items())},
        actual_full=sites - 96 * cases[0],
        actual_early=actual,
        ties={
            m: sum(not r["trials"][m]["strict"] for r in data)
            for m in ("early", "full", "grouped")
        },
    )


def decisions(verification, ci):
    def positive(t, controls):
        return all(
            ci[f"{t}/{j}/{u}"]["low"] > 0 for j in controls for u in ("hit", "joint")
        )

    a = verification["counts"]
    certified = a["early_vs_grouped_winner"] == 0 and a["early_vs_grouped_scores"] == 0
    identical = a["early_vs_full_winner"] == 0
    return dict(
        optical=positive("optical", ("auxiliary", "edit", "spelling")),
        recheck=positive("recheck", ("combined", "spelling", "log_spelling")),
        certified=certified,
        exact_batched=identical,
        faster=certified and identical and ci["full/early/ms"]["low"] > 0,
    )


def main(pin):
    t = s.begin("result")
    b, data, refs, answers, previous, mark = access(pin)
    b |= s.bind(s.R / "result.py", prior.R / "result.py", prior.prior.R / "result.py")
    rows = [grade(*v) for v in zip(data, refs, answers, previous, strict=True)]
    table = aggregate(rows)
    pair = pairs(data, refs, rows)
    ci = paired(rows)
    decision = decisions(mark, ci)
    key = c.rows(s.W / s.CREDIT, rows)
    s.release(
        "result",
        t,
        b,
        seal=pin,
        ledger=key,
        groups=table,
        paired=pair,
        contrasts=ci,
        decisions=decision,
        ns=latency(data),
        usage=usage(data),
        seed=SEED,
        draws=DRAWS,
    )
    print(decision, table["all"]["arms"]["recheck"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
