"""Check both interventions on the stored pixels and rescore private replies."""

from collections import defaultdict
import re
import sys
import numpy as np

from research.visual_dialogue import common as c
from research.printed_language import project as pages
from . import grade, study as s


def verify_geometry():
    n = 0
    for item in pages.source_records():
        if "__qa_" not in item["id"]:
            continue
        page = pages.image(item)
        values = np.array(page)
        base = values[values.min(2) < 255].tobytes()
        for view in s.VIEWS:
            out, m = grade.seal.project.layer.project(page, view)
            a = np.array(out)
            assert a[a.min(2) < 255].tobytes() == base
            # Find gaps as complete maximal runs, independently of the forward map.
            for indices, axis, size in (
                (m.columns, 0, out.width),
                (m.rows, 1, out.height),
            ):
                ink = (values < 255).any((axis, 2))
                left = {"patch": 8, "merge": 16}.get(view, 0)
                field = bytes(ink.astype("uint8"))
                delta = 0
                keep = dict(indices)
                for match in re.finditer(b"\x00+", field):
                    i, j = match.span()
                    if 3 <= j - i <= 31:
                        if view in ("tight", "flow") and axis == 0:
                            for z in range(i + 2, j):
                                assert z not in keep
                            delta += 2 + i - j
                        if (
                            view in ("lines", "flow")
                            and axis == 1
                            and i > 0
                            and j < len(field)
                        ):
                            delta += 8
                    if j < len(field):
                        assert keep[j] == j + left + delta
                assert size == 32 * ((len(field) + delta + 31) // 32 + 1)
            n += 1
    return n


def agreement(report, answers, pool):
    texts = grade.prompts(pool)
    rows = list(c.consume(grade.ROWS, report["files"]))

    def clean(x):
        return re.sub("\\s+", "", x or "")

    tab = defaultdict(dict)
    for out, src in zip(rows, answers, strict=True):
        layout, instance = src["case"].split("__")
        key, view = instance[:7], instance[8:]
        expected = pool[key]["answer"]
        assert key == out["key"] and view == out["view"]
        assert src["packet"] == out["packet"] and src["arm"] == out["arm"]
        actual = src["answer"] or ""
        assert len(actual) == src["size"] or not src["clear"]
        right = bool(
            src["clear"]
            and src["stop"] in c.STOP
            and len(actual) <= 128
            and clean(actual) == clean(expected)
        )
        assert out["complete"] == right
        table = tab[layout, src["arm"], view]
        assert key not in table
        if view == "normal" and layout == "fixed_cells":
            page = texts[key]
            col = "".join(
                line[-1]
                for line in (
                    page[j : j + 32].ljust(32) for j in range(0, len(page), 32)
                )
            )
            for n in (4, 8):
                for label, x in (("vertical", col), ("horizontal", page)):
                    assert (out[label] >= n) == (
                        len(clean(x)) >= n and clean(actual).startswith(clean(x)[:n])
                    )
        table[key] = right
    assert len(tab) == 42 and all(len(x) == 32 for x in tab.values())
    for layout in grade.LAYOUT:
        baseline = tab[layout, "original", "normal"]
        for arm in grade.METHODS:
            a = tab[layout, arm, "normal"]
            m = report["table"][layout][arm]
            assert sum(a.values()) == m["exact"]
            assert sum(a[k] and not baseline[k] for k in a) == m["gains"]
            assert sum(baseline[k] and not a[k] for k in a) == m["losses"]
            for label in ("question_blank", "passage_blank"):
                assert sum(tab[layout, arm, label].values()) == m["erased"][label]

            def pair(seq):
                return [seq[f"qa_{j:02}_a"] + seq[f"qa_{j:02}_b"] for j in range(1, 17)]

            assert pair(a).count(2) == m["both"]
            change = np.subtract(pair(a), pair(baseline))
            ids = np.random.default_rng(20261226).choice(16, size=(10000, 16))
            hist = np.bincount(change[ids].sum(axis=1) + 32, minlength=65)
            values = np.repeat(np.arange(-32, 33), hist) / 32
            endpoints = []
            for p in (0.025, 0.975):
                i = int(p * 9999)
                endpoints.append(
                    values[i] + (p * 9999 - i) * (values[i + 1] - values[i])
                )
            assert np.allclose(endpoints, m["ci"], atol=1e-12, rtol=0)
    return len(rows)


def main(pin):
    t = s.begin("recount")
    r = s.read("result", pin)
    native, pool, _, _ = grade.sources(r["sealed"])
    assert agreement(r, native, pool) == 1344
    assert verify_geometry() == 1152
    g = r["table"]
    left = g["fixed_cells"]["flow"]
    right = g["proportional"]["flow"]
    assert r["accepted"] == (
        left["ci"][0] > 0
        and right["exact"] >= g["proportional"]["original"]["exact"]
        and all(x <= 2 for m in (left, right) for x in m["erased"].values())
    )
    b = r["bindings"] | s.bind(s.path("result"), s.R / "recount.py")
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        passed=True,
        answers=1344,
        views=1152,
        intervals=14,
        method="Second source, geometry, direction and score comparison. Shared decoder and previous panel.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
