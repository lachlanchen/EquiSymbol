"""Two questions, two pictures and one sampling unit per passage."""

from itertools import combinations
from zipfile import ZipFile
import sys
import numpy as np
from research.two_questions import registered
from research.paired_type import grade as prev

from . import emit as p, study as s
from .study import c

LOG = "scored.jsonl.gz"
GROUPS = ("en", "zh", "other")
DRAWS = 10000


def references(pin):
    done = s.read("seal", pin)
    assert done["verified"] and done["counts"]["sessions"] == p.TOTAL
    raw = s.read("read", done["read"])
    docs = p.e.records(s.ROSTER)
    values = registered.targets(docs)
    refs = {row["id"]: row for row in values}
    for row in docs:
        v = refs[row["id"]]
        assert v["key"] == row["key"] and len(v["targets"]) == 2
        assert all(
            q and all(0 <= a < b <= len(row["passage"]) for a, b in q)
            for q in v["targets"]
        )
    return raw, docs, refs


def draws():
    generator = np.random.Generator(np.random.PCG64(s.SEED + 1))
    return {name: generator.integers(128, size=(DRAWS, 128)) for name in ("en", "zh")}


def group(row):
    return "other" if row["view"] in p.sheets.STYLES else row["key"][:2]


def summarize(rows):
    out = {}
    differences = {}
    choice = draws()
    for key in GROUPS:
        group_rows = [r for r in rows if group(r) == key]
        views = list(p.sheets.STYLES if key == "other" else p.e.VIEW)
        layout = list(s.ALL) + ([n + "_other" for n in s.ALL] if key == "other" else [])
        ids = sorted({r["i"] for r in group_rows})
        assert len(ids) == 128
        out[key] = {}
        matrix = {}
        for method in layout:
            parts = [r for r in group_rows if r["trial"] == method]
            keyed = {(r["i"], r["view"]): r for r in parts}
            assert len(keyed) == len(parts) == 256
            out[key][method] = dict(
                all=prev.summarize(parts),
                by_view={
                    name: prev.summarize([r for r in parts if r["view"] == name])
                    for name in views
                },
            )
            matrix[method] = np.stack(
                [
                    np.mean([prev.indicators(keyed[i, v]) for v in views], axis=0)
                    for i in ids
                ]
            )
        ix = choice[key if key == "en" else "zh"]
        counts = np.apply_along_axis(np.bincount, 1, ix, minlength=len(ids))
        comparisons = [(later, earlier) for earlier, later in combinations(s.ALL, 2)]
        if key == "other":
            comparisons.extend((name, name + "_other") for name in s.ALL)
        differences[key] = {}
        for method, base in comparisons:
            diff = matrix[method] - matrix[base]
            diff[:, -1] *= -1
            interval = np.quantile(counts @ diff / len(ids), [0.025, 0.975], axis=0)
            differences[key][method + "-" + base] = {
                k: v.tolist()
                for k, v in zip(
                    (*prev.HEADS[:-1], "edit_reduction"),
                    np.vstack([diff.mean(0), interval]).T,
                    strict=True,
                )
            }
    return out, differences


def decide(summary, changes):
    test = changes["other"]

    def improved(label):
        row = test[label]
        return row["exact"][1] > 0 and row["edit_reduction"][1] > 0

    flags = {}
    for method in ("hands", "predict"):
        flags[method] = {
            "original": improved(method + "-original"),
            "print": improved(method + "-print"),
            "retention": all(
                changes[k][method + "-original"]["exact"][0] >= -0.03
                for k in ("en", "zh")
            ),
            "displaced": test[method + "-" + method + "_other"]["exact"][1] > 0,
            "delivery": all(
                summary[k][method]["all"]["means"]["delivery"] >= 0.95 for k in GROUPS
            ),
        }
    eligible = {k: all(v.values()) for k, v in flags.items()}
    gain = improved("predict-hands")
    choice = "hands" if eligible["hands"] else None
    if eligible["predict"] and (choice is None or gain):
        choice = "predict"
    return dict(
        gates=flags,
        eligible=eligible,
        drawings=improved("hands-print"),
        prediction=gain,
        candidate=choice,
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        s.R / "emit.py",
        "research/two_questions/registered.py",
        prev.s.R / "grade.py",
        prev.e.source.s.R / "grade.py",
        c.check(s.path("seal"), pin),
        c.check(prev.SHEET.OUT, prev.REFERENCE),
    )
    raw, docs, refs = references(pin)
    with ZipFile(s.file(raw, p.ZIP)) as z:
        records = [prev.once(row, docs, refs, z) for row in s.rows(raw, p.LOG)]
    assert len(records) == p.TOTAL
    summary, changes = summarize(records)
    decision = decide(summary, changes)
    files = {LOG: c.rows(s.W / LOG, records)}
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        files=files,
        summary=summary,
        contrasts=changes,
        decision=decision,
    )


if __name__ == "__main__":
    main(sys.argv[1])
