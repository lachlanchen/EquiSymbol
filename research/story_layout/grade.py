"""Measure the prediction before and after reflow, retaining portraits of each page."""

from collections import defaultdict
from zipfile import ZipFile
import sys
import numpy as np
from research.paired_type import grade as scoring
from . import emit as p, study as s
from .study import c

LOG = "grades.jsonl.gz"
FIELDS = (*scoring.HEADS[:-1], "edit_reduction")
METHODS = p.previous.s.ALL


def references(pin):
    done = s.read("seal", pin)
    assert done["verified"]
    output = s.read("read", done["read"])
    branch = s.read("source", output["source"])
    docs = p.reserve.inputs(branch)
    assert done["counts"]["sessions"] == p.total(len(docs))
    refs = {r["id"]: r for r in s.rows(branch, p.reserve.GOLD)}
    assert len(refs) == len(docs)
    for d in docs:
        row = refs[d["id"]]
        assert (
            row["key"] == d["key"]
            and len(row["ids"]) == len(set(row["ids"])) == len(row["targets"]) == 2
        )
        assert all(
            q and all(0 <= i < j <= len(d["passage"]) for i, j in q)
            for q in row["targets"]
        )
    return output, docs, refs


def summarize(records, n):
    groups = defaultdict(dict)
    for r in records:
        if r["view"] == "type":
            method = face = "type"
        else:
            face, version = r["view"].split("_")
            method = r["trial"] + ("_flow" if version == "flow" else "")
        key = (r["i"], face)
        assert key not in groups[method]
        groups[method][key] = r
    summary = {}
    contrasts = {}
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    draws = rng.integers(n, size=(10000, n))
    counts = np.apply_along_axis(np.bincount, 1, draws, minlength=n)
    controls = [
        ("hands", "hands_other"),
        ("cover", "repeat"),
        ("cross", "row"),
        ("cross", "cover"),
        ("type", "hands"),
    ]
    for key, faces in (("writing", p.printer.FACES[:2]), ("print", ("basic",))):
        table = {}
        matrix = {}
        for method in (
            "type",
            "hands_other",
            *METHODS,
            *(m + "_flow" for m in METHODS),
        ):
            rows = groups[method]
            names = ("type",) if method == "type" else faces
            chosen = [rows[i, f] for i in range(n) for f in names]
            table[method] = dict(
                all=scoring.summarize(chosen),
                by_face={
                    f: scoring.summarize([rows[i, f] for i in range(n)]) for f in names
                },
            )
            matrix[method] = (
                np.stack([scoring.indicators(r) for r in chosen])
                .reshape(n, len(names), 6)
                .mean(1)
            )
        summary[key] = table
        contrasts[key] = {}
        for left, right in controls + [(m, m + "_flow") for m in METHODS]:
            delta = (matrix[left] - matrix[right]) * [1, 1, 1, 1, 1, -1]
            interval = np.quantile(counts @ delta / n, [0.025, 0.975], axis=0)
            contrasts[key][left + "-" + right] = {
                k: list(map(float, v))
                for k, v in zip(
                    FIELDS, np.vstack([delta.mean(0), interval]).T, strict=True
                )
            }
    return summary, contrasts


def decide(n, contrasts):
    ok = n >= 48

    def benefit(name):
        return all(
            contrasts["writing"][name][metric][1] > 0
            for metric in ("exact", "edit_reduction")
        )

    return dict(
        qualified=ok, interaction=ok and benefit("cross-row") and benefit("cross-cover")
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        s.R / "emit.py",
        scoring.s.R / "grade.py",
        scoring.e.source.s.R / "grade.py",
        c.check(s.path("seal"), pin),
    )
    output, docs, labels = references(pin)
    with ZipFile(s.file(output, p.ZIP)) as z:
        grades = [scoring.once(r, docs, labels, z) for r in s.rows(output, p.LOG)]
    assert len(grades) == p.total(len(docs))
    summary, contrasts = summarize(grades, len(docs))
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        files={LOG: c.rows(s.W / LOG, grades)},
        n=len(docs),
        summary=summary,
        contrasts=contrasts,
        decision=decide(len(docs), contrasts),
    )


if __name__ == "__main__":
    main(sys.argv[1])
