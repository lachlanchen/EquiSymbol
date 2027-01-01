"""Reconstruct credits from sealed replies and resample at the level of the document."""

from collections import defaultdict
from math import fsum, isclose
import sys
from zipfile import ZipFile

import numpy as np

from research.two_sided_ink.check import text_credits
from . import grade as g, emit as p, study as s
from .study import c


def location(raw, text, spans, centres):
    if raw["stop"] != "complete" or raw["word"] is not None:
        return False, False
    read = {
        i
        for i, (x, y) in enumerate(centres)
        if not text[i].isspace()
        and any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in raw["boxes"])
    }
    strict = original = False
    if read:
        for lft, rgt in spans:
            if not text_credits(raw["answer"]["text"], [text[lft:rgt]], "zh")[0]:
                continue
            target = {k for k in range(lft, rgt) if not text[k].isspace()}
            ok = len(target & read)
            if ok:
                strict |= ok / (len(target) + len(read) - ok) >= 0.8
                original |= ok / len(read) >= 0.8 and ok / len(target) >= 0.8
    return strict, original


def row_values(log, doc, truth, places):
    value = np.zeros(8)
    exact = []
    for k, answer in enumerate(log["events"]):
        complete = answer["stop"] == "complete"
        text = answer["answer"]["text"] if complete else None
        hit, f1 = text_credits(
            text, [doc["passage"][i:j] for i, j in truth[k]], doc["key"][:2]
        )
        exact.append(hit)
        value[0] += hit / 2
        value[2] += f1 / 2
        value[3] += complete / 2
        value[4] += (text is not None) / 2
        if places:
            flags = location(answer, doc["passage"], truth[k], places)
            value[6:] += np.array(flags) / 2
    value[1] = int(all(exact))
    return value, exact


def recount(record, closure):
    saved = s.rows(record, g.LOG)
    material = g.material(s.read("population", closure["population"]))
    seen = defaultdict(dict)
    total = 0
    for method, pin in closure["readings"].items():
        reading = s.read(p.READS[method], pin)
        with ZipFile(s.file(reading, reading["archive"])) as z:
            for log in s.rows(reading, reading["log"]):
                row = next(saved)
                kind, arm, view, i = (
                    log["group"],
                    log["method"],
                    log["view"],
                    log["position"],
                )
                assert (kind, arm, view, i) == (
                    row["group"],
                    row["mode"],
                    row["view"],
                    row["i"],
                )
                docs, labels = g.pair(material, kind)
                doc = docs[i]
                assert doc["id"] == row["id"] == log["id"]
                places = None
                if kind in g.FACES:
                    places = g.positions(kind, doc["passage"], view.split("_")[0])[
                        "boxes"
                    ]
                terms = labels[doc["id"]]["targets"]
                v, hits = row_values(log, doc, terms, places)
                a = log["events"][0]
                page = a.get("page") if a["stop"] == "complete" else None
                x, y = g.old.pixel.errors(page, docs[log["read"]]["passage"], z)
                assert (x, y) == (row["edits"], row["marks"])
                v[5] = -x / y
                assert hits == [k["exact"] for k in row["events"]]
                assert bool(v[1]) == row["both"]
                assert isclose(
                    v[2], sum(k["f1"] for k in row["events"]) / 2, abs_tol=1e-13
                )
                assert [a.get("answer", {}).get("sha") for a in log["events"]] == row[
                    "replies"
                ]
                if places:
                    for k, a in enumerate(log["events"]):
                        assert location(a, doc["passage"], terms[k], places) == (
                            row["placed"][k],
                            row["legacy"][k],
                        )
                key = (kind, arm)
                assert (i, view) not in seen[key]
                seen[key][i, view] = v
                total += 1
    assert next(saved, None) is None and total == record["sessions"]
    return seen


def aggregate(group, which, seen):
    grouped = defaultdict(list)
    for (i, v), values in seen[group].items():
        if which is None or which == v:
            grouped[i].append(values)
    rows = [grouped[i] for i in sorted(grouped)]
    assert all(len(part) == len(rows[0]) for part in rows)
    return np.array(rows).mean(1), 2 * len(rows[0])


def replay(seen, record):
    n = 0
    error = 0
    for (group, method), data in seen.items():
        summaries = record["summary"][group][method]
        for face in [None, *summaries["views"]]:
            values, k = aggregate((group, method), face, seen)
            info = summaries["all"] if face is None else summaries["views"][face]
            assert k * len(values) == info["answers"]
            assert round(values[:, 0].sum() * k) == info["hits"]
            assert round(values[:, 1].sum() * k / 2) == info["pairs"]
            assert round(values[:, 3].sum() * k) == info["completed"]
            if info["located"] is not None:
                assert round(values[:, 6].sum() * k) == info["located"]
                assert round(values[:, 7].sum() * k) == info["old_location"]
            for name, by_face in record["differences"][group].items():
                left, right = name.split("_vs_")
                if left != method:
                    continue
                ctrl = ("other", method) if right == "other" else (group, right)
                assert set(seen[ctrl]) == set(data)
                delta = values - aggregate(ctrl, face, seen)[0]
                bench = by_face["all"] if face is None else by_face["views"][face]
                size = len(delta)
                rng = np.random.Generator(np.random.PCG64(s.SEED))
                draws = rng.choice(size, (10000, size), replace=True)
                for j, col in enumerate(g.COLUMNS):
                    if col not in bench:
                        assert j >= 6 and (right == "other" or info["located"] is None)
                        continue
                    points = delta[:, j]
                    avg = fsum(points) / size
                    ci = np.quantile(points[draws].mean(1), [0.025, 0.975])
                    error = max(
                        error,
                        max(
                            abs(x - y)
                            for x, y in zip([avg, *ci], bench[col], strict=True)
                        ),
                    )
                    n += 1
    assert n > 0 and error < 1e-12
    return n, error


def approve(record):
    primary = record["differences"]["intact"]
    tests = {}
    eligible = {}
    for method, other in [("pressure", "hands"), ("predict", "pressure")]:
        conditions = [
            primary[method + "_vs_" + other]["all"][k][1]
            for k in ("exact", "located", "edit_reduction")
        ]
        conditions.append(primary[method + "_vs_other"]["all"]["exact"][1])
        tests[method] = record["decision"]["qualified"] and min(conditions) > 0
        assert tests[method] == record["decision"]["tests"][method]["transfer"]
        complete = all(
            100 * v[method]["all"]["completed"] >= 97 * v[method]["all"]["answers"]
            for k, v in record["summary"].items()
            if k not in ("typed", "other")
        )
        retain = all(
            100
            * (
                record["summary"][lang][method]["all"]["hits"]
                - record["summary"][lang]["hands"]["all"]["hits"]
            )
            >= -3 * record["summary"][lang]["hands"]["all"]["answers"]
            for lang in ("en", "zh")
        )
        each = all(
            v["exact"][0] > 0 for v in primary[method + "_vs_hands"]["views"].values()
        )
        eligible[method] = tests[method] and retain and complete and each
        assert eligible[method] == record["decision"]["tests"][method]["app"]
    if tests["pressure"]:
        for k in ("predict", "pressure"):
            if eligible[k]:
                return k
    return None


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        "research/two_sided_ink/check.py",
        c.check(s.path("result"), pin),
    )
    record = s.read("result", pin)
    closure = s.read("freeze", record["freeze"])
    data = recount(record, closure)
    n, error = replay(data, record)
    live = approve(record)
    assert live == record["decision"]["pending_recount"]
    s.finish(
        "check",
        t,
        b,
        result=pin,
        application=live,
        questions=2 * sum(len(v) for v in data.values()),
        estimates=n,
        max_difference=error,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
