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
GROUPS = ("fresh", "en", "zh", "other")
DRAWS = 10000


def references(pin):
    done = s.read("seal", pin)
    assert done["verified"]
    raw = s.read("read", done["read"])
    docs = p.e.records(p.previous.ROSTER)
    source = s.read("source", raw["source"])
    fresh = p.reserve.inputs(source)
    fixed = list(registered.targets(docs))
    values = fixed + list(s.rows(source, p.reserve.GOLD))
    all_docs = docs + fresh
    assert len(values) == len(all_docs) and done["counts"]["sessions"] == p.total(
        len(all_docs)
    )
    refs = {r["id"]: r for r in values}
    assert len(refs) == len(all_docs)
    for i, r in enumerate(all_docs):
        q = refs[r["id"]]
        assert i == r["ordinal"] and r["key"] == q["key"] and len(q["targets"]) == 2
        assert all(
            v and all(0 <= a < b <= len(r["passage"]) for a, b in v)
            for v in q["targets"]
        )
    return raw, all_docs, refs


def draws(n):
    return np.random.Generator(np.random.PCG64(s.SEED + 1)).integers(n, size=(DRAWS, n))


def group(row):
    if row["i"] >= 256:
        return "fresh"
    return "other" if row["view"] in p.sheets.STYLES else row["key"][:2]


def summarize(rows):
    out = {}
    differences = {}
    for key in GROUPS:
        group_rows = [r for r in rows if group(r) == key]
        views = list(p.sheets.STYLES if key in ("other", "fresh") else p.e.VIEW)
        layout = list(s.ALL) + ([n + "_other" for n in s.ALL] if key == "fresh" else [])
        ids = sorted({r["i"] for r in group_rows})
        assert len(ids) == 128 or key == "fresh" and 2 <= len(ids) <= 128
        out[key] = {}
        matrix = {}
        for method in layout:
            parts = [r for r in group_rows if r["trial"] == method]
            keyed = {(r["i"], r["view"]): r for r in parts}
            assert len(keyed) == len(parts) == 2 * len(ids)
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
        ix = draws(len(ids))
        counts = np.apply_along_axis(np.bincount, 1, ix, minlength=len(ids))
        comparisons = [(later, earlier) for earlier, later in combinations(s.ALL, 2)]
        if key == "fresh":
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
    def improves(k):
        return all(
            changes["fresh"][k][metric][1] > 0 for metric in ("exact", "edit_reduction")
        )

    ok = summary["fresh"]["hands"]["all"]["answers"] >= 48 * 4
    cover = ok and improves("cover-repeat")
    cross = ok and all(improves("cross-" + arm) for arm in ("row", "cover"))
    rules = {}
    for arm in ("repeat", "cover", "cross"):

        def delivery(key):
            r = summary[key][arm]["all"]
            return 20 * r["completed"] >= 19 * r["answers"]

        rules[arm] = dict(
            eligible=ok,
            method={"repeat": True, "cover": cover, "cross": cross}[arm],
            ahead=improves(arm + "-hands"),
            displaced=changes["fresh"][arm + "-" + arm + "_other"]["exact"][1] > 0,
            delivery=all(delivery(k) for k in GROUPS),
            retained=all(
                changes[k][arm + "-hands"]["exact"][1] > -0.03 for k in ("en", "zh")
            ),
        )
    candidate = next(
        (k for k in ("cross", "cover", "repeat") if all(rules[k].values())), None
    )
    return dict(
        qualified=ok,
        coverage=cover,
        interaction=cross,
        rules=rules,
        candidate=candidate,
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
    assert len(records) == p.total(len(docs))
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
