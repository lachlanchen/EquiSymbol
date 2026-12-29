"""Independent CMRC publisher join, per-pixel reproduction and article bootstrap."""

from collections import defaultdict
from io import BytesIO
from math import isclose
from zipfile import ZipFile
import sys
import numpy as np
from PIL import Image
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from research.press_test import review
from . import study as s, write
from .study import c


def rgba(data):
    with Image.open(BytesIO(data)) as pic:
        return np.array(pic.convert("RGBA"))


def crop(origin, box):
    left, top, right, bottom = box
    assert 0 <= left < right <= origin.shape[1] and 0 <= top < bottom <= origin.shape[0]
    return origin[top:bottom, left:right]


def pixels(packet, page, r):
    if not r["complete"]:
        assert not r["files"] and not r["answer_boxes"]
        return 0
    i, j = r["interval"]
    marks = r["source"][i:j]
    assert marks == r["boxes"] and 0 < len(marks) <= 128
    draw = rgba(s.cmrc.s.take(packet, r["files"]["answer.png"]))
    strip = Carrier.receive(lexicon(), s.cmrc.s.take(packet, r["files"]["answer.eqg"]))
    assert not strip.corrections and r["files"] == r["hashes"]
    for raw, res, cell in zip(marks, r["answer_boxes"], strip.ink.cells, strict=True):
        x = crop(page, raw)
        assert np.array_equal(x, crop(draw, res))
        assert cell.text is None and np.array_equal(x, cell.pixels())
    return len(marks)


def answer(page, actual, question, line, data, row):
    p = question["answers"][0]
    start = p["answer_start"]
    end = start + len(p["text"])
    assert page[start:end] == p["text"]
    hit, first, score, places = review.inspect(question, data, page, line, (start, end))
    assert (hit, first) == (row["hit"], row["first"])
    assert abs(score - row["ordered"]) < 1e-12
    assert places == tuple(
        row[k] for k in ("cells", "visible", "first_marks", "present", "support")
    )
    take = 0
    idle = 0
    dx = dy = 0.0
    for box in data["source"]:
        j = line(box)
        if j < 0:
            idle += 1
        elif not page[j].isspace():
            take += 1
            a, b, d, e = actual[j]
            dx += abs((a + d) / 2 - (box[0] + box[2]) / 2)
            dy += abs((b + e) / 2 - (box[1] + box[3]) / 2)
    assert (take, take - places[1], idle) == (
        row["mapped"],
        row["extra"],
        row["orphan"],
    )
    assert abs(dx - row["x_abs"]) < 1.0e-7 and abs(dy - row["y_abs"]) < 1.0e-7
    return [hit, first, score, places[-1]]


def recount(doc, matrix):
    intervals = 0
    for panel, results in doc["panels"].items():
        n = results["n"]
        rows = {}
        for key, entry in results["results"].items():
            raw = np.array(matrix[panel, key])
            assert len(raw) == 2 * n
            hit, first, f1, seen = raw.T
            correct = hit[::2] * hit[1::2]
            assert (
                correct.sum() == entry["hit_pairs"] and int(hit.sum()) == entry["hit"]
            )
            assert int(first.sum()) == entry["first"] and isclose(
                float(f1.mean()), entry["f1"], abs_tol=1e-12
            )
            assert entry["support_pairs"] == int(seen[::2] @ seen[1::2])
            rows[key] = correct
        for method in s.ALL:
            rows[method + "/four"] = np.minimum(
                rows[method + "/serif"], rows[method + "/jpeg"]
            )
        for k in s.ARMS:
            for item in (*s.FORMS, "four"):
                rows[k + "/" + item] = np.mean(
                    [rows[k + seed + "/" + item] for seed in ("1", "2")], axis=0
                )
        assert {k: float(v.sum()) for k, v in rows.items()} == results[
            "decision_counts"
        ]
        rng = np.random.default_rng(612332)
        weights = np.stack(
            [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(10000)]
        )
        for k, cuts in results["paired"].items():
            a, b = k.split("-")
            for condition, report in cuts.items():
                x = rows[a + "/" + condition]
                y = rows[b + "/" + condition]
                draws = (weights @ x - weights @ y) / n
                np.testing.assert_allclose(
                    np.quantile(draws, [0.025, 0.975]),
                    report["interval"],
                    atol=1e-12,
                    rtol=0.0,
                )
                assert abs(x.mean() - y.mean() - report["mean"]) < 1e-12
                assert (np.count_nonzero(x > y), np.count_nonzero(x < y)) == (
                    report["gains"],
                    report["losses"],
                )
                intervals += 1
    return intervals


def check_release(doc, grids):
    x = doc["panels"]["repeated"]
    y = doc["panels"]["additional"]
    eligible = []

    def ahead(k, other):
        return all(
            r["paired"][k + "-" + other]["four"]["interval"][0] > 0 for r in (x, y)
        )

    for k in ("flow", "density", "point"):
        ok = (
            ahead(k, "original")
            and y["paired"][k + "-older"]["four"]["interval"][0] > 0
        )
        ok = ok and y["decision_counts"][k + "1/four"] >= y["n"] / 3 and grids
        for r in (x, y):
            values = r["decision_counts"]
            ok = (
                ok
                and min(values[k + "/book"], values[k + "1/book"])
                >= values["original/book"] - 2
            )
        assert ok == doc["eligibility"]["options"][k]["promote"]
        if ok:
            eligible.append(k + "1")
    assert doc["eligibility"]["main"] == next(iter(eligible), None)
    for key, left, right in (
        ("density_over_point", "density", "point"),
        ("flow_over_point", "flow", "point"),
        ("flow_effect", "flow", "density"),
    ):
        assert doc["eligibility"][key] == ahead(left, right)


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "check.py",
        s.path("result"),
        s.cmrc.s.R / "review.py",
        "equisymbol/visible_reply.py",
    )
    doc = s.read("result", pin)
    data = s.read("seal", doc["seal"])
    head = s.read("write", data["write"])
    assert (
        data["verified"]
        and data["files"] == head["files"]
        and doc["rows"] == head["calls"]
    )
    cohort = s.read("reservation", head["reservation"])
    gold = s.rows(cohort, s.GOLD)
    graded = s.rows(doc, "observations.gz")
    observed = {(r["article"], r["question"], r["form"], r["arm"]): r for r in graded}
    assert len(observed) == len(graded) == doc["rows"]
    with s.cmrc.edition() as auth:
        origin = c.check(auth.DEV, auth.CHECKS[auth.DEV])
        b.update(c.pins([origin]))
        pub = {p["id"]: p for d in c.read(origin)["data"] for p in d["paragraphs"]}
    stream = c.consume(s.W / write.LEDGER, head["files"][write.LEDGER])
    matrix = defaultdict(list)
    n = 0
    gr = 0
    matched = 0
    with ZipFile(s.asset(head, write.PACK)) as out, ZipFile(
        s.asset(cohort, s.IMAGES)
    ) as z:
        for ix, case in enumerate(s.rows(cohort, s.SOURCE)):
            row = gold[ix]
            article = pub[case["id"]]
            assert row["passage"] == article["context"] and case["id"] == row["id"]
            for prompt in case["questions"]:
                question = next(q for q in article["qas"] if q["id"] == prompt["id"])
                assert prompt["q"] == question["question"]
                for form in s.FORMS:
                    mark = case["media"][form]
                    image = rgba(s.cmrc.s.take(z, mark))
                    area = row["areas"][form]
                    order = review.Page(area)
                    all_grid = []
                    seen = set()
                    for _ in range(len(s.ALL)):
                        r = next(stream)
                        name = r["arm"]
                        assert name in s.ALL and name not in seen
                        seen.add(name)
                        assert r["media"] == mark and r["prompt"] == c.digest(
                            prompt["q"]
                        )
                        assert (
                            r["id"] == case["id"]
                            and r["question"] == prompt["id"]
                            and r["form"] == form
                        )
                        result = observed.pop((r["id"], r["question"], form, name))
                        assert (
                            result["response"] == r["files"]
                            and result["interval"] == r["interval"]
                        )
                        assert (
                            r["stop"] == result["stop"]
                            and r["status"] == result["status"]
                        )
                        score = answer(row["passage"], area, question, order, r, result)
                        matrix[case["panel"], name + "/" + form].append(score)
                        n += pixels(out, image, r)
                        if form == "grid" and r["auto"] is not None:
                            all_grid.append(
                                (
                                    r["status"],
                                    r["source"],
                                    r["interval"],
                                    r["files"],
                                    r["question_boxes"],
                                    r["answer_boxes"],
                                )
                            )
                    if form == "grid":
                        gr += 1
                        matched += int(
                            len(all_grid) == len(s.ALL)
                            and all(h == all_grid[0] for h in all_grid)
                        )
            if ix % 16 == 15:
                print("publisher", ix + 1, n, flush=True)
    assert not observed and next(stream, None) is None and n == data["marks"]
    assert matched == data["identical_grid"] and gr == data["grids"]
    intervals = recount(doc, matrix)
    check_release(doc, gr == matched)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        verified=True,
        intervals=intervals,
        calls=doc["rows"],
        marks=n,
        grids=gr,
        matched=matched,
        panels={k: r["n"] for k, r in doc["panels"].items()},
        decision=doc["eligibility"]["main"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
