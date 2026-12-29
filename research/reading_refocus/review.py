"""Independently enumerate the available addresses and recompute every interval."""

from collections import defaultdict
from statistics import median
import sys
import numpy as np
from research.press_test import review as old
from . import grade as g, study as s
from .study import c


def read(raw, pages, keys):
    publisher = {p["id"]: p for a in c.read(raw)["data"] for p in a["paragraphs"]}
    rank = []
    requests = {}
    for row, sol in zip(pages, keys, strict=True):
        page = publisher[row["id"]]
        assert page["context"] == row["passage"] and row["id"] == sol["id"]
        for req in row["questions"]:
            quest = next(t for t in page["qas"] if t["id"] == req["id"])
            assert quest["question"] == req["q"]
            p = quest["answers"][0]["answer_start"]
            text = quest["answers"][0]["text"]
            bounds = (p, p + len(text))
            assert page["context"][slice(*bounds)] == text
            rank.append(req["id"])
            requests[req["id"]] = (
                page,
                quest,
                bounds,
                {f: old.Page(sol["areas"][f]) for f in s.FORMS},
            )
    assert len(requests) == len(rank) == 192
    return requests, rank


def recount(q, release, responses, saved, sheet):
    original = q.read("result", release["decision"]["result"])
    closed = q.read("seal", original["seal"])
    companion = q.read("write", closed["write"])
    inp, pages = q.inputs(s.QUESTIONS)
    table, rank = read(q.DEV, pages, q.records(inp, "answers.gz"))
    ink = q.records(companion, "ink.gz")
    entries = defaultdict(dict)
    for row in responses + ink:
        key = row["question"]
        form = row["form"]
        name = row.get("arm", "ink") + "/" + form
        page, quest, spot, layouts = table[key]
        assert row["id"] == page["id"] and key not in entries[name]
        found, first, sim, mapped = old.inspect(
            quest, row, page["context"], layouts[form], spot
        )
        record = sheet.pop((name, key))
        assert record["article"] == row["id"] and record["complete"] == int(
            row["complete"]
        )
        assert (record["hit"], record["first"]) == (found, first)
        assert abs(sim - record["ordered"]) < 1e-14
        assert all(record[k] == row[k] for k in ("frame", "seconds", "stop", "status"))
        if mapped is not None:
            assert (
                tuple(
                    record[k]
                    for k in ("cells", "visible", "first_marks", "present", "support")
                )
                == mapped
            )
        entries[name][key] = (found, sim, row["frame"] + row["seconds"], record)
    assert not sheet and set(entries) == set(saved["summary"])
    success = {}
    clocks = {}
    for name, by_id in entries.items():
        rows = [by_id[key] for key in rank]
        case = saved["summary"][name]
        assert case["n"] == len(rows) == len(by_id)
        assert case["articles"] == len(rows) // 2
        assert abs(case["f1"] - sum(y[1] for y in rows) / len(rows)) < 1e-14
        assert abs(case["all_s"] - sum(y[2] for y in rows)) < 1e-8
        assert case["median_all_s"] == median(y[2] for y in rows)
        hits = np.array([y[0] for y in rows]).reshape(-1, 2)
        both = hits.min(1)
        assert int(hits.sum()) == case["hit"] and int(both.sum()) == case["hit_pairs"]
        for k in (
            "present",
            "first_marks",
            "support",
            "visible",
            "cells",
            "complete",
            "first",
        ):
            if k in case:
                assert sum(v[-1][k] for v in rows) == case[k]
        success[name] = both
        clocks[name] = np.asarray([y[2] for y in rows]).reshape(-1, 2).sum(1)
    for arm, n in saved["four"].items():
        both = np.minimum(success[arm + "/jpeg"], success[arm + "/serif"])
        assert int(both.sum()) == n
        success[arm + "/four"] = both
    return success, clocks


def statistics(saved, success, clocks):
    n = 96
    assert saved["seed"] == 512243
    rng = np.random.Generator(np.random.PCG64(512243))
    weights = np.asarray(
        [np.bincount(draw, minlength=n) for draw in rng.integers(0, n, (10000, n))]
    )

    def reference(arm, form):
        index = arm + "/" + form
        if index in success:
            return success[index]
        return np.mean([success[arm + seed + "/" + form] for seed in ("1", "2")], 0)

    def check(a, b):
        assert np.allclose(a, b, atol=2e-11, rtol=1e-12)

    observed = 0
    assert set(saved["paired"]) == set(g.COMPARISONS)
    for k, pair in saved["paired"].items():
        a, b = g.COMPARISONS[k]
        assert (pair["left"], pair["right"]) == (a, b)
        required = (
            {"jpeg", "serif", "four"}
            if b == "ink"
            else {"grid", "jpeg", "serif", "four"}
        )
        assert set(pair["values"]) == required
        for form, item in pair["values"].items():
            x, y = reference(a, form), reference(b, form)
            draws = (weights @ x - weights @ y) / n
            check(np.quantile(draws, [0.025, 0.975]), item["interval"])
            observed += 1
            assert item["improved"] == int((x > y).sum()) and item["worse"] == int(
                (x < y).sum()
            )
            check(item["mean"], (x.sum() - y.sum()) / n)
            ix, iy = a + "/" + form, b + "/" + form
            assert ("times" in item) == (ix in clocks and iy in clocks)
            if "times" in item:
                ratio = item["times"]
                left, right = clocks[ix], clocks[iy]
                values = (weights @ right) / (weights @ left)
                check(np.quantile(values, [0.025, 0.975]), ratio["interval"])
                check(np.sum(right) / np.sum(left), ratio["ratio"])
                observed += 1

    def positive(key):
        return saved["paired"][key]["values"]["four"]["interval"][0] > 0

    first = saved["paired"]["first"]["values"]
    can_open = (
        positive("candidate")
        and positive("first")
        and first["grid"]["interval"][0] > -0.03
        and min(first[v]["mean"] for v in ("jpeg", "serif")) >= 0
    )
    mechanism = positive("aligned") and positive("adjacent")
    hundred = saved["paired"]["hundred"]["values"]
    speed = all(
        hundred[v]["times"]["interval"][0] > 100 and hundred[v]["interval"][0] > -0.03
        for v in ("serif", "jpeg")
    )
    for k, test in (("offer", can_open), ("mechanism", mechanism), ("hundred", speed)):
        assert bool(test) == saved["decision"][k]
    return observed


def main(pin):
    t, b = s.begin(
        "review", s.R / "review.py", s.path("result"), s.cmrc.s.R / "review.py"
    )
    saved = s.read("result", pin)
    release, responses = g.records(saved["seal"])
    rows = {
        (d["arm"], d["question"]): d
        for d in c.consume(s.W / "marks.gz", saved["files"]["marks.gz"])
    }
    count = len(rows)
    assert count == 4416
    with s.cmrc.edition() as q:
        success, clocks = recount(q, release, responses, saved, rows)
    intervals = statistics(saved, success, clocks)
    s.publish(
        "review",
        t,
        b,
        verified=True,
        result=pin,
        source=s.QUESTIONS,
        articles=96,
        questions=192,
        calls=count,
        new=len(responses),
        intervals=intervals,
        four=saved["four"],
        decision=saved["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
