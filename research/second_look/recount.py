"""Recompute the location choice, actual views and article intervals.

The numerical forecaster, rendering libraries and existing glyph interpreter
are shared with the writer. This check does not retrain or select a model.
"""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
import sys
import numpy as np
import torch
from PIL import Image

from equisymbol.visual_dialogue import change_field as field, page_phase, ink
from research.visual_dialogue import common as c
from research.twin_print import pairs, draw
from research.printed_language import grade as previous
from . import study as s, project, seal, grade


def locate(page, profile):
    signal = np.repeat(np.asarray(profile, dtype=np.int64), 8)[: page.height]
    n = min(page.height, 96)
    scores = np.convolve(signal, np.ones(n, dtype=np.int64), "valid")
    return int(scores.argmax()), int(scores.max())


def verify(meta, rows):
    fit = s.read("fit", meta["fit"])
    detector = field.Model.load(s.WEIGHTS, fit["weights"])
    frozen = c.consume(project.FOLDER / project.MASKS, meta["files"][project.MASKS])
    locations = 0
    for k, ((j, group), item, (src, page)) in enumerate(
        zip(
            groupby(rows, key=lambda r: r["k"]),
            frozen,
            project.images(meta),
            strict=True,
        )
    ):
        group = list(group)
        assert k == j == item["k"] and item["rgb"] == sha256(page.tobytes()).hexdigest()
        assert page.height == item["h"]
        by = {r["view"]: r for r in group}
        expected = (
            {"full", "predicted", "last"}
            if src["panel"] == "reserved"
            else {"predicted"}
        )
        assert set(by) == expected
        focus = detector.read(page)
        assert list(focus.rows[::8]) == item["profile"]
        top, mass = locate(page, item["profile"])
        assert (top, mass) == (item["top"], item["mass"])
        shifted, recipe = page_phase.project(page, "flow")
        assert recipe.recover(shifted).tobytes() == page.tobytes()
        places = {"last": max(0, page.height - 96), "predicted": top, "full": None}
        original = ink.visual_hash(page)
        first = ink.visual_hash(shifted)
        for view, r in by.items():
            assert all(r[key] == x for key, x in src.items())
            assert original == r["source"] and r["pos"] == places[view]
            parts = [first]
            if places[view] is not None:
                start = places[view]
                raw = np.asarray(page)[start : start + 96]
                image = Image.fromarray(raw.repeat(2, 0).repeat(2, 1))
                parts.append(ink.visual_hash(image))
            assert r["images"] == parts
        locations += 1
    return locations


def independent(meta, rows, gradebook, report):
    scores = report["evaluated"]["scores"]
    targets = s.base.read("pairs", meta["course"])
    keys = {
        (a["id"], i): y["answer"]
        for a in c.consume(pairs.ANSWERS, targets["files"][pairs.ANSWERS.name])
        for i, y in enumerate(a["answers"])
    }
    assert len(keys) == 192
    other = c.read(
        previous.s.PARENT
        / "artifacts"
        / next(iter(previous.project.SOURCES.values()))
        / "references.json",
        previous.KEYS,
    )["reference_rows"]
    pilot = {r["id"]: r["answer"] for r in other if r["kind"] == "qa"}
    flags = iter(gradebook)
    layout = Counter()
    counts = Counter()
    hits = Counter()
    cases = defaultdict(set)
    books = report["pilot"]["scores"]
    for r in rows:
        name = r["view"]
        closed = r["stop"] in c.STOP
        assert 0 < r["steps"] <= 128 and (closed or r["steps"] == 128)
        ok = closed and r["clear"] and r["size"] <= 128
        if r["panel"] == "reserved":
            actual = keys[r["id"], r["question"]]
        else:
            task = r["id"].split("__")[1]
            code = "_".join(task.split("_")[:3])
            actual = pilot[code]
        true = bool(
            ok
            and (r["answer"] or "").split()
            and "".join((r["answer"] or "").split()) == "".join(actual.split())
        )
        if r["panel"] == "pilot":
            key = r["layout"] + "/" + r["condition"]
            counts[key] += true
            if true:
                cases[key].add(code)
            continue
        g = next(flags)
        for key in ("packet", "article", "question", "place", "layout", "view"):
            assert r[key] == g[key]
        assert g["exact"] == true
        layout[name, r["place"], r["layout"]] += true
        hits[name, r["place"], r["article"]] += true
    assert next(flags, None) is None
    for key, value in counts.items():
        assert books[key]["complete"] == value
        if key.endswith("/normal"):
            names = {k.rsplit("_", 1)[0] for k in cases[key]}
            assert books[key]["paired"] == len(cases[key]) - len(names)
            assert books[key]["previous"] == len(
                {f"qa_{k}" for k in previous.PRIOR[key.split("/")[0]]} & cases[key]
            )
    review = previous.s.read("result", report["pilot"]["book_result"])
    for tag in ("book/normal", "book/prefix_blank"):
        assert books[tag] == review["groups"]["plane"][tag]
    assert previous.decision(books) == report["pilot"]["decision"]
    for (name, place, style), total in layout.items():
        assert total == scores[name]["by"][place][style]["hits"]
    earlier = grade.older(meta)
    v = {}
    for name in s.MODES:
        v[name] = tuple(
            np.array([hits[name, p, i] for i in range(96)]) for p in ("end", "first")
        )
        complete = sum((v[name][0] + v[name][1]) == 8)
        assert complete == scores[name]["eight"]
    samples = np.random.Generator(np.random.PCG64(1200484)).integers(
        0, 96, size=(10000, 96)
    )
    for label, d in report["evaluated"]["intervals"].items():
        target, measure = label.split("/")
        a, b = v["predicted"]
        if target.startswith("flow-"):
            arm = target.split("-")[1]
            right = np.array(
                [
                    sum(
                        earlier[arm, i, j, face]["exact"]
                        for j in (0, 1)
                        for face in draw.LAYOUTS
                    )
                    for i in range(96)
                ]
            )
            delta = (a - right) * 0.25
        else:
            u, w = v[target]
            delta = (
                (a - u) * 0.25
                if measure == "end"
                else ((a + b == 8).astype(int) - (u + w == 8).astype(int))
            )
        low, high = np.quantile(np.take(delta, samples).sum(1) / 96, [0.025, 0.975])
        assert np.allclose(
            [low, high, delta.mean()],
            [d["lower"], d["upper"], d["delta"]],
            rtol=0,
            atol=1e-14,
        )
        assert (
            int((delta > 0).sum()) == d["gains"]
            and int((delta < 0).sum()) == d["losses"]
        )
    intervals = report["evaluated"]["intervals"]
    passed = (
        intervals["full/eight"]["lower"] > 0
        and intervals["last/eight"]["lower"] > 0
        and intervals["full/end"]["lower"] > -0.05
    )
    assert report["evaluated"]["passed"] == passed
    assert report["eligible"] == (passed and report["pilot"]["decision"]["passed"])
    return len(intervals)


def main(pin):
    t = s.begin("recount")
    torch.set_num_threads(1)
    r = s.read("result", pin)
    rows, data, _ = seal.read(r["sealed"], replay=True)
    count = verify(data, rows)
    intervals = independent(data, rows, c.consume(grade.ROWS, r["grades"]), r)
    assert count == 960 and intervals == 6
    b = r["bindings"] | s.bind(s.path("result"), s.R / "recount.py")
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        passed=True,
        intervals=intervals,
        decisions=len(rows),
        locations=count,
        books=r["pilot"]["reused"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
