"""Compare the same located answers with and without local word structure."""

import sys
from zipfile import ZipFile
import numpy as np
from research.writing_hands import grade as hx
from . import study as s, emit
from .study import c

prev = hx.prev
LOG = "scored.jsonl.gz"
GROUPS = ("en", "zh", "new", "displaced", "stream")


def group(row):
    if row["displaced"]:
        return "displaced"
    if row["arm"] == "stream":
        return "stream"
    if row["view"] in hx.p.sheets.STYLES:
        return "new"
    return row["key"][:2]


def score(raw, docs, targets):
    with ZipFile(s.file(raw, emit.ZIP)) as z:
        for entry in s.rows(raw, emit.LOG):
            r = prev.once(entry, docs, targets, z)
            select = dict(r, arm=entry["arm"], displaced=entry["displaced"])
            yield dict(r, group=group(select), mode=entry["method"])


def compare(values):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    counts = {
        name: np.apply_along_axis(
            np.bincount, 1, rng.integers(128, size=(10000, 128)), minlength=128
        )
        for name in ("en", "zh")
    }
    summaries = {}
    table = {}
    for name in GROUPS:
        rows = [r for r in values if r["group"] == name]
        views = hx.p.e.VIEW if name in ("en", "zh") else hx.p.sheets.STYLES
        ids = sorted({r["i"] for r in rows})
        assert len(views) == 2 and len(ids) == 128
        summaries[name] = {}
        for mode in s.ARMS:
            subset = [r for r in rows if r["mode"] == mode]
            keyed = {(q["i"], q["view"]): q for q in subset}
            assert len(keyed) == len(subset) == 256
            summaries[name][mode] = dict(
                all=prev.summarize(subset),
                views={
                    v: prev.summarize([q for q in subset if q["view"] == v])
                    for v in views
                },
            )
            table[name, mode] = np.stack(
                [
                    np.mean([prev.indicators(keyed[i, v]) for v in views], axis=0)
                    for i in ids
                ]
            )
    changes = {}
    for name in GROUPS:
        use = counts["en" if name == "en" else "zh"]
        pairs = [
            ("forward-local", "forward", name, "local"),
            ("forward-backward", "forward", name, "backward"),
            ("backward-local", "backward", name, "local"),
        ]
        if name == "new":
            pairs.extend((m + "-displaced", m, "displaced", m) for m in s.ARMS)
        changes[name] = {}
        for label, j, r, k in pairs:
            diff = table[name, j] - table[r, k]
            diff[:, -1] *= -1
            bounds = np.percentile(use @ diff / 128, [2.5, 97.5], axis=0)
            changes[name][label] = dict(
                zip(
                    (*prev.HEADS[:-1], "edit_reduction"),
                    np.vstack([diff.mean(0), bounds]).T.tolist(),
                    strict=True,
                )
            )
    return summaries, changes


def decide(summary, d):
    def exact(name):
        return d[name]["forward-local"]["exact"][1]

    def marks(rival):
        return d["new"]["forward-" + rival]["edit_reduction"][1]

    checks = {
        "exact_change": exact("new") > 0,
        "edit_reduction": marks("local") > 0,
        "right_page": d["new"]["forward-displaced"]["exact"][1] > 0,
        **{
            k + "_delivery": summary[k]["forward"]["all"]["completed"] >= 0.97 * 512
            for k in ("en", "zh", "new", "stream")
        },
        **{k + "_retention": exact(k) > -0.03 for k in ("en", "zh", "stream")},
    }
    return dict(
        tests=checks, qualified=all(checks.values()), order=marks("backward") > 0
    )


def main(pin):
    verified = s.read("seal", pin)
    assert verified["verified"] and verified["counts"]["sessions"] == emit.TOTAL
    original = s.read("read", verified["read"])
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        s.R / "emit.py",
        "research/writing_hands/grade.py",
        "research/two_questions/registered.py",
        prev.s.R / "grade.py",
        prev.e.source.s.R / "grade.py",
        c.check(s.path("seal"), pin),
        c.check(prev.SHEET.OUT, prev.REFERENCE),
    )
    _, closure, _ = s.anchor()
    _, docs, refs = hx.references(closure)
    rows = list(score(original, docs, refs))
    assert len(rows) == emit.TOTAL
    summary, changes = compare(rows)
    files = {LOG: c.rows(s.W / LOG, rows)}
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        summary=summary,
        changes=changes,
        decision=decide(summary, changes),
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
