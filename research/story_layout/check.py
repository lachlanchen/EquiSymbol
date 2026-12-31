"""Independent score, address and resampling audit. No neural calls."""

from collections import Counter, defaultdict
import math
import sys
from zipfile import ZipFile
import numpy as np

from research.stream_camera.grade import errors
from research.grid_crossing import check as earlier
from . import grade as g, study as s
from .study import c

LABELS = ("exact", "both", "f1", "delivery", "legible", "edit_reduction")


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        "research/grid_crossing/check.py",
        c.check(s.path("result"), pin),
    )
    result = s.read("result", pin)
    output, docs, answers = g.references(result["seal"])
    n = len(docs)
    assert result["n"] == n
    counts = Counter()
    samples = defaultdict(dict)
    with ZipFile(s.file(output, g.p.ZIP)) as z:
        for r, grade in zip(
            s.rows(output, g.p.LOG), s.rows(result, g.LOG), strict=True
        ):
            i = r["position"]
            page = docs[i]
            assert (
                grade["i"] == i
                and r["id"] == page["id"] == grade["id"]
                and r["view"] == grade["view"]
            )
            target = answers[r["id"]]["targets"]
            assert r["read"] == ((i + 1) % n if r["displaced"] else i)
            vals = []
            for j, event in enumerate(r["events"]):
                gold = [page["passage"][x:y] for x, y in target[j]]
                hit, f1, ok, visible = earlier.compare(event, "zh", gold)
                row = grade["events"][j]
                assert (hit, ok, visible) == (
                    row["exact"],
                    row["delivered"],
                    row["readable"],
                )
                assert math.isclose(f1, row["f1"], abs_tol=1e-13)
                counts["answers"] += 1
                vals.append((hit, f1, ok, visible))
            m, a = errors(r["events"][0].get("page"), docs[r["read"]]["passage"], z)
            assert (m, a) == (grade["edits"], grade["marks"])
            hit, f1, ok, visible = np.mean(vals, axis=0)
            name = r["method"] + ("_other" if r["displaced"] else "")
            assert grade["trial"] == name
            if r["view"].endswith("_flow"):
                name += "_flow"
            face = r["view"].split("_")[0]
            key = (name, face)
            assert key not in samples[i]
            samples[i][key] = [hit, float(hit == 1), f1, ok, visible, -m / a]
    assert counts["answers"] == 68 * n and all(len(samples[i]) == 34 for i in range(n))
    changes = []

    def check(actual, expected):
        changes.append(float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)))))

    indices = np.random.default_rng(30270401).integers(n, size=(10000, n))
    for tag, faces in (("writing", ("kai", "long")), ("print", ("basic",))):
        stats = {}
        for method, report in result["summary"][tag].items():
            names = faces if method != "type" else ("type",)
            raw = np.array(
                [[samples[i][method, face] for i in range(n)] for face in names]
            )

            def verify(q, v):
                check(
                    [q["hits"], q["completed"], q["pairs"]],
                    [2 * v[..., 0].sum(), 2 * v[..., 3].sum(), v[..., 1].sum()],
                )
                check(
                    [q["means"][key] for key in LABELS[:-1] + ("error",)],
                    v.reshape(-1, 6).mean(0) * [1, 1, 1, 1, 1, -1],
                )

            verify(report["all"], raw)
            for j, face in enumerate(names):
                verify(report["by_face"][face], raw[j])
            stats[method] = raw.mean(0)
        assert len(stats) == 12 and len(result["contrasts"][tag]) == 10
        for pair, table in result["contrasts"][tag].items():
            left, right = pair.split("-")
            for j, k in enumerate(LABELS):
                v = stats[left][:, j] - stats[right][:, j]
                vals = v[indices].mean(1)
                check(table[k], [v.mean(), *np.percentile(vals, [2.5, 97.5])])
    assert max(changes) < 1e-10
    d = result["decision"]
    assert d["qualified"] == (n >= 48)
    assert d["interaction"] == (
        n >= 48
        and min(
            result["contrasts"]["writing"][k][m][1]
            for k in ("cross-row", "cross-cover")
            for m in ("exact", "edit_reduction")
        )
        > 0
    )
    s.finish(
        "check",
        t,
        b,
        verified=True,
        result=pin,
        answers=counts["answers"],
        checks=len(changes),
        max_delta=max(changes),
        decision=d,
    )


if __name__ == "__main__":
    main(sys.argv[1])
