"""Recompute every link count, scoring decision and paired interval from private ledgers."""

from math import fsum
import sys

import numpy as np
from research.document_eye import atlas, correspond, grade as base
from research.reading_glance import grade as visual
from research.reading_glance.study import c, e, p
from . import study as t
from .study import g


def verify_links(freeze, written, rows):
    ledger = list(c.consume(t.W / t.ROWS, freeze["files"][t.ROWS]))
    answers = list(c.consume(g.W / visual.LEDGER, written["files"][visual.LEDGER]))
    src, compact, units, native = g.enrollment(freeze["guide"])
    refs = base.truth(src, units)
    groups, _ = atlas.names()
    count = 0
    with e.archive(compact, e.BANK) as bank:
        for n, (x, r, w, u, original) in enumerate(
            zip(ledger, rows, answers, units, native, strict=True)
        ):
            assert (
                n == r["index"] == x["index"] == w["index"]
                and x["source"] == r["source"] == w["source"]
            )
            tiles, h = e.load(bank, n)
            assert h == x["bank"] == original["bank"]
            target = atlas.sites(groups, refs[n])
            retained = target[atlas.valid(target, *u["size"])]
            matches = correspond.align(tiles["coords"], retained)
            true = {i for i, k in enumerate(matches) if k >= 0 and retained[k, 5] > 0}
            goal = int(sum(int(s) for s in target[:, 5]))
            assert goal == r["positive"]
            grid = original["emitted"][p.id_of("predict", "normal", "grid")]["sites"]
            choices = {"grid": grid}

            def key(name):
                trace = x["writers"][name]["normal"]
                total = len(trace["offsets"])
                return (
                    (-1, 0, name == "wide")
                    if trace["log_mass"] is None
                    else (
                        1 - len(trace["missing"]) / total,
                        trace["log_mass"] / total,
                        name == "wide",
                    )
                )

            # Compare support by integer cross-products to avoid a floating tie.
            def better(y, v):
                b, a = x["writers"][y]["normal"], x["writers"][v]["normal"]
                if b["log_mass"] is None:
                    return False
                if a["log_mass"] is None:
                    return True
                h, k = len(a["offsets"]), len(b["offsets"])
                diff = h * len(b["sites"]) - k * len(a["sites"])
                return diff > 0 if diff else key(y)[1] > key(v)[1]

            pick = "guided" if better("guided", "wide") else "wide"
            assert (
                pick == r["chosen"] == x["chosen"]
                and r["same"] == x["same"]
                and r["agree"] == w["agree"]
            )
            for name in (*t.WRITERS, "chosen"):
                src_name = pick if name == "chosen" else name
                assert all(
                    r["replies"][name][k] == w["arms"][src_name][k]
                    for k in ("normalized", "lcs", "status", "stopped")
                )
            for name, items in x["writers"].items():
                for way, d in items.items():
                    path = [
                        i
                        for i, confidence in zip(
                            d["addresses"], d["support"], strict=True
                        )
                        if confidence >= 0.5
                    ]
                    assert (
                        path == d["sites"]
                        and tiles["frames"][path].tolist() == d["rectangles"]
                    )
                    head = name + "/" + way
                    a = r["addresses"][head]
                    assert a["missing"] == len(d["offsets"]) - len(path)
                    assert a["full"] == int(len(path) > 0 and not a["missing"])
                    choices[head] = path
            for name, ids in choices.items():
                correct = len(true.intersection(ids))
                record = r["addresses"][name]
                assert (
                    len(set(ids)) == len(ids) == record["sites"]
                    and correct == record["hits"]
                )
                assert record["address"] == 2 * correct / max(1, goal + len(ids))
                count += 1
    return count


def independent(rows, reported):
    n = len(rows)
    assert reported["n"] == n and reported["positives"] == sum(
        row["positive"] for row in rows
    )
    assert reported["guided_chosen"] == sum(row["chosen"] == "guided" for row in rows)
    largest = 0.0
    count = 0

    def close(x, y):
        nonlocal largest
        err = abs(x - y)
        largest = max(largest, err)
        assert err < 1e-10, (x, y)

    for k, v in reported["addresses"].items():
        subset = [row["addresses"][k] for row in rows]
        for metric in ("hits", "sites", "missing", "returned", "full"):
            assert v[metric] == sum(a[metric] for a in subset)
        close(v["mean_address_f1"], fsum(a["address"] for a in subset) / n)
    for k, v in reported["answers"].items():
        d = [r["replies"][k] for r in rows]
        supported = [
            r["addresses"][(k if k != "chosen" else r["chosen"]) + "/normal"]["full"]
            for r in rows
        ]
        assert sum(supported) == v["full"]
        assert (
            sum(x["normalized"] for x, yes in zip(d, supported, strict=True) if yes)
            == v["exact_given_full"]
        )
        assert v["full"] == v["errors_given_full"] + v["exact_given_full"]
        assert sum(x["normalized"] for x in d) == v["normalized"]
        assert sum(x["stopped"] for x in d) == v["stopped"]
        assert sum(x["status"] == "cap" for x in d) == v["caps"]
        close(fsum(x["lcs"] for x in d) / n, v["lcs"])
        close(fsum(x["seconds"] for x in d), v["seconds"])
    shared = [
        r for r in rows if sum(r["replies"][k]["normalized"] for k in t.WRITERS) == 0
    ]
    yes = [
        r
        for r in shared
        if r["addresses"]["guided/normal"]["full"]
        and r["addresses"]["wide/normal"]["full"]
    ]
    assert reported["shared_misses"] == dict(
        all=len(shared),
        agreed=sum(r["agree"] for r in shared),
        same=sum(r["same"] for r in shared),
        both_full=len(yes),
        same_and_both_full=sum(r["same"] for r in yes),
    )
    weights = np.array(
        [
            np.bincount(r, minlength=n)
            for r in np.random.default_rng(512062).choice(n, (10000, n))
        ]
    )

    def check(first, second, metric, out, group):
        nonlocal count
        changes = np.array(
            [r[group][first][metric] - r[group][second][metric] for r in rows], float
        )
        close(fsum(changes) / n, out["change"])
        assert (changes > 0).sum() == out["gains"] and (changes < 0).sum() == out[
            "losses"
        ]
        lower, upper = np.quantile(weights @ changes / n, [0.025, 0.975])
        close(lower, out["limits"][0])
        close(upper, out["limits"][1])
        count += 1
        return lower > 0

    addr = []
    for writer, block in reported["paired_address"].items():
        for comp, contrast in block.items():
            take = check(writer + "/normal", comp, "address", contrast, "addresses")
            if writer == "wide":
                addr.append(take)
    decision = [
        check("chosen", comp, metric, out, "replies")
        for comp, table in reported["paired_answers"].items()
        for metric, out in table.items()
    ]
    assert len(addr) == 3 and len(decision) == 4 and count == 10
    assert reported["decision"] == dict(
        address_gain=all(addr), replace_wide=all(decision)
    )
    return dict(largest=float(largest), paired=count)


def main(pin):
    tick, b = t.start("recount", t.R / "recount.py", t.path("freeze"), t.path("result"))
    result = t.read("result", pin)
    freeze = t.read("freeze", result["freeze"])
    written = g.read("result", result["glance"])
    rows = list(c.consume(t.W / t.SCORES, result["files"][t.SCORES]))
    assert len(rows) == 256
    count = verify_links(freeze, written, rows)
    assert count == 7 * 256
    t.publish(
        "recount",
        tick,
        b,
        verified=True,
        result=pin,
        n=len(rows),
        link_sets=count,
        **independent(rows, result),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
