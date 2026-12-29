"""Independent check of picture delivery time and paired whole-page decisions."""

from collections import defaultdict
from math import fsum
import sys

import numpy as np

from research.press_test import review
from . import study as s
from .study import c


def recount(q, run):
    d, inputs = q.inputs(s.PRIOR)
    pages = q.records(d, "answers.gz")
    publisher = {p["id"]: p for a in c.read(q.DEV)["data"] for p in a["paragraphs"]}
    lookup = {}
    for page, src in zip(pages, inputs, strict=True):
        original = publisher[src["id"]]
        for req in page["questions"]:
            question = next(a for a in original["qas"] if a["id"] == req["id"])
            gold = question["answers"][0]
            x = gold["answer_start"]
            lookup[question["id"]] = (
                src,
                question,
                (x, x + len(gold["text"])),
                {form: review.Page(page["areas"][form]) for form in s.FORMS},
            )
    assert len(lookup) == 192
    groups = defaultdict(lambda: defaultdict(dict))

    def add(row, tag):
        ix = row["question"]
        form = row["form"]
        src, reference, first, grid = lookup[ix]
        assert row["id"] == src["id"]
        correct = review.inspect(reference, row, src["passage"], grid[form], first)[0]
        prices = groups[(tag, form)][ix]
        lap = row.get("lap", 0)
        assert (
            lap not in prices
            and 0 <= lap < s.REPEAT
            and row["seconds"] >= 0.0
            and row["frame"] >= 0.0
        )
        prices[lap] = (row["seconds"], row["frame"], correct, int(row["complete"]))

    prior = q.read("result", run["meta"]["old_result"])
    archive = q.read("write", q.read("seal", prior["seal"])["write"])
    for r in q.records(archive, "ink.gz"):
        add(r, "ink")
    for r in c.consume(s.W / "replies.gz", run["files"]["replies.gz"]):
        add(r, r["arm"] + "/" + r["method"])
    return list(lookup), groups


def cases(data, ids):
    pages = {}
    for k, entries in data.items():
        arms = 1 if k[0] == "ink" else s.REPEAT
        assert set(entries) == set(ids)
        complete = 0
        a = []
        for i in ids:
            calls = [entries[i][lap] for lap in range(arms)]
            complete += sum(r[3] for r in calls)
            a.append(
                (
                    fsum(r[0] for r in calls) / arms,
                    fsum(r[0] + r[1] for r in calls) / arms,
                    int(all(r[2] for r in calls)),
                )
            )
        x = np.array(a).reshape(-1, 2, 3)
        pages[k] = dict(
            core=x[:, :, 0],
            full=x[:, :, 1],
            hit=x[:, :, 2].astype(int),
            complete=complete,
            calls=len(ids) * arms,
        )
    return pages


def weights(seed):
    samples = np.random.Generator(np.random.PCG64(seed)).integers(96, size=960000)
    groups = np.empty((10001, 96), dtype=float)
    groups[0] = 1.0
    for j, x in enumerate(samples.reshape(-1, 96), 1):
        groups[j] = np.bincount(x, minlength=96)
    return groups


def verify(w, ref, candidate, stats):
    for k in ["core", "full", "both"]:
        if k == "both":

            def both(a):
                return a["hit"].prod(axis=1)

            y = w @ (both(candidate) - both(ref)) / 96.0
        else:

            def paired(a):
                return w @ (a[k][:, 0] + a[k][:, 1])

            y = paired(ref) / paired(candidate)
        assert np.isfinite(y).all()
        observed = [y[0], *np.percentile(y[1:], [2.5, 97.5])]
        np.testing.assert_allclose(
            observed, [stats[k]["mean"], *stats[k]["interval"]], rtol=1e-11, atol=2e-13
        )


def main(pin):
    t, b = s.begin(
        "check", s.R / "check.py", s.path("result"), s.cmrc.s.R / "review.py"
    )
    d = s.read("result", pin)
    seal = s.read("seal", d["seal"])
    run = s.read("write", seal["write"])
    assert seal["files"] == run["files"] and d["seed"] == s.SEED == 512244
    assert seal["verified"] and seal["replies"] == run["calls"]
    assert s.admit(run["meta"]["review"], run["meta"]["focus"]) == run["meta"]
    for name in run["files"]:
        s.asset(run, name)
    with s.cmrc.edition() as q:
        raw = cases(*recount(q, run))
    tables = list(c.consume(s.W / "prices.gz", d["files"]["prices.gz"]))
    assert (
        len(tables)
        == len(raw)
        == len(d["counts"])
        == 6 * len(run["meta"]["weights"]) + 2
    )
    assert {(r["method"], r["form"]) for r in tables} == set(raw)
    for p in tables:
        ix = p["method"], p["form"]
        money = raw[ix]
        counts = d["counts"]["/".join(ix)]
        for k in ("core", "full", "hit"):
            np.testing.assert_allclose(money[k], p[k], rtol=1e-12, atol=1e-14)
        assert counts["complete"] == money["complete"] and counts["n"] == money["calls"]
        assert int(money["hit"].sum()) == counts["hits"]
        assert int(np.count_nonzero(money["hit"].sum(1) == 2)) == counts["both"]
        for k in ("core", "full"):
            np.testing.assert_allclose(
                counts["seconds"][k]["total"],
                money[k].sum() * money["calls"] / 192,
                rtol=1e-12,
            )
    w = weights(d["seed"])
    intervals = 0
    independent = {}
    for arm in run["meta"]["weights"]:
        exact = faster = hundred = True
        for form in s.FORMS:
            key = arm + "/" + form
            candidate = raw[arm + "/overlap", form]
            totals = d["contrasts"][key]
            verify(w, raw[arm + "/standard", form], candidate, totals["control"])
            intervals += 3
            if not seal["checks"][key]["changed"]:
                assert np.array_equal(
                    candidate["hit"], raw[arm + "/standard", form]["hit"]
                )
            else:
                exact = False
            faster &= totals["control"]["full"]["interval"][0] > 1
            if form != "grid":
                verify(w, raw["ink", form], candidate, totals["ink"])
                intervals += 3
                hundred &= (
                    totals["ink"]["full"]["interval"][0] > 100
                    and totals["ink"]["both"]["interval"][0] > -0.03
                )
        independent[arm] = dict(
            unchanged=exact,
            faster=faster,
            offer=exact and faster,
            hundred=exact and hundred,
        )
    assert independent == d["decision"] and intervals == 15 * len(independent)
    s.publish(
        "check",
        t,
        b,
        verified=True,
        result=pin,
        decision=independent,
        intervals=intervals,
        replies=seal["replies"],
        ink_replies=384,
        articles=96,
        questions=192,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
