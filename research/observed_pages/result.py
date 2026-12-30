"""Grade actual delivered outputs only after the joint roster closes."""

from __future__ import annotations

from collections import Counter
import sys
import unicodedata
import numpy as np
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein
from . import study as s, client
from .study import c, source


def closure(pin):
    report = s.read("client", pin)
    assert report["reservation"] == client.RESERVE and report["admission"] == c.sha(
        client.BINDINGS
    )
    prep = s.read("reserve", report["reservation"])
    cases, questions = s.inputs(prep)
    assert len(cases) == len(questions)
    rows = list(c.consume(s.W / client.SAVE, report["files"][client.SAVE]))
    assert len(rows) == report["completed"] == len(cases) * len(s.METHODS) * 2
    for req, row in zip(s.plan(cases), rows, strict=True):
        client.check(req, row)
    for mode in s.METHODS:
        assert (
            client.describe([r for r in rows if r["mode"] == mode])
            == report["summary"][mode]
        )
    return cases, rows


def references(cases):
    want = {x["id"]: x for x in cases}
    found = {}
    for part, (f, n, h) in enumerate(source.members()):
        source.check(f, n, h)
        for offset, r in enumerate(
            pq.read_table(
                f,
                columns=["id", "type", "dataset_name", "question", "answers"],
                use_threads=False,
            ).to_pylist()
        ):
            if r["id"] not in want:
                continue
            x = want.pop(r["id"])
            assert (
                x["part"] == part
                and x["offset"] == offset
                and x["question"] == c.digest(r["question"])
            )
            assert (
                x["dataset"] == r["dataset_name"]
                and r["type"] == "cognition VQA " + x["language"]
            )
            labels = r["answers"] or []
            assert isinstance(labels, list) and all(isinstance(a, str) for a in labels)
            found[x["id"]] = labels
    assert not want
    return found


def normalize(value):
    return "".join(unicodedata.normalize("NFKC", value or "").casefold().split())


def grade(row, labels):
    x = normalize(row["answer"])
    gold = {normalize(t) for t in labels} - {""}
    valid = bool(row["complete"] and row["marks"] > 0 and x)
    value = (
        max((Levenshtein.normalized_similarity(x, y) for y in gold), default=0.0)
        if valid
        else 0.0
    )
    return int(valid and x in gold), float(value)


def draws(groups, nboot=10000):
    parts = []
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    for ids in groups:
        pairs = rng.integers(len(ids), size=(nboot, (len(ids) + 1) // 2))
        slots = (pairs[:, :, None] + np.arange(2)) % len(ids)
        parts.append(np.array(ids)[slots.reshape(nboot, -1)[:, : len(ids)]])
    return np.hstack(parts)


def draw_offsets(strata, nboot=10000):
    # Publisher identifiers locate answers. The score arrays are stacked in
    # the order in which the strata are passed to this comparison.
    offset = 0
    groups = []
    for group in strata:
        groups.append(range(offset, offset + len(group)))
        offset += len(group)
    return draws(groups, nboot)


def interval(x, idx):
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5], axis=0)
    return [
        dict(mean=float(m), low=float(a), high=float(b))
        for m, a, b in zip(x.mean(0), lo, hi, strict=True)
    ]


def analyse(cases, rows, refs):
    by = {(r["id"], r["mode"], r["side"]): r for r in rows}
    groups = {k: [x["id"] for x in cases if x["dataset"] == k] for k, _, _ in s.KINDS}
    allgroups = list(groups.values())
    pairs = []
    comparisons = {}
    for k in [*groups, "pooled"]:
        strata = allgroups if k == "pooled" else [groups[k]]
        ids = [i for group in strata for i in group]
        idx = draw_offsets(strata)
        a = {
            mode: {side: [by[i, mode, side] for i in ids] for side in s.PICTURES}
            for mode in s.METHODS
        }
        scores = {
            m: {
                side: np.array([grade(r, refs[r["id"]]) for r in lst])
                for side, lst in d.items()
            }
            for m, d in a.items()
        }
        result = {}
        for m, arr in scores.items():
            sides = {}
            for side, v in arr.items():
                calls = a[m][side]
                count = client.describe(calls)
                seconds = np.array([x["elapsed"] for x in calls])
                if k != "pooled":
                    for r, point in zip(calls, v, strict=True):
                        pairs.append(
                            dict(
                                index=r["index"],
                                arm=m,
                                side=side,
                                serial=r["serial"],
                                exact=int(point[0]),
                                similarity=float(point[1]),
                                status=r["stop"],
                                clipped=r.get("field_clipped"),
                                complete=r["complete"],
                                marks=r["marks"],
                                spelling=bool(normalize(r["answer"])),
                                seconds=r["elapsed"],
                            )
                        )
                sides[side] = dict(
                    count,
                    exact=int(v[:, 0].sum()),
                    similarity=float(v[:, 1].mean()),
                    p95=float(np.percentile(seconds, 95)),
                    clipped=sum(bool(x.get("field_clipped")) for x in calls),
                    letters=sum(bool(normalize(x["answer"])) for x in calls),
                )
            source = interval(arr["original"] - arr["displaced"], idx)
            wide = interval(arr["original"] - scores["wide"]["original"], idx)
            result[m] = dict(
                **sides,
                source=source,
                wide=wide,
                ratio=sides["original"]["total_seconds"]
                and sum(r["elapsed"] for r in a["wide"]["original"])
                / sides["original"]["total_seconds"],
            )
        comparisons[k] = dict(
            n=len(ids),
            empty=sum(not any(map(normalize, refs[i])) for i in ids),
            decisions=result,
            modalities=["exact", "similarity"],
        )
    assert len(pairs) == len(rows)
    return comparisons, sorted(pairs, key=lambda x: x["serial"])


def main(pin):
    t, b = s.begin("result", s.R / "client.py", s.path("client"), s.path("reserve"))
    cases, rows = closure(pin)
    refs = references(cases)
    summary, pairs = analyse(cases, rows, refs)
    h = c.rows(s.A / "observations.jsonl.gz", pairs)
    eq = [r for r in rows if r.get("picture")]
    fresh = Counter(
        r["mode"] for r in eq if r["picture"] == cases[r["owner"]]["picture"]
    )
    s.finish(
        "result",
        t,
        b,
        client=pin,
        observations=h,
        summary=summary,
        rgb_reports=dict(Counter(r["mode"] for r in eq)),
        same_pixels=dict(fresh),
        seed=s.SEED,
        reference_counts=dict(Counter(str(len(t)) for t in refs.values())),
    )
    print(
        [
            (k, {m: r["original"]["exact"] for m, r in v["decisions"].items()})
            for k, v in summary.items()
        ]
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
