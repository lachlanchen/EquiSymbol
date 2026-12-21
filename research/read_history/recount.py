"""Count exact row hashes independently and bootstrap the paired differences."""

from collections import Counter
from itertools import product
import sys
import numpy as np
from research.script_history.pages import ORDER
from . import study as s, grade
from .study import c, t


def directions(d):
    a = [r["logits"] for r in d["order"]["trials"]]
    delta = [(u - v) * ((-1) ** j) for j, (u, v) in enumerate(a)]
    return dict(
        local=d["local"]["probabilities"][2] > d["local"]["probabilities"][1],
        single=delta[0] < 0,
        cross=sum(delta) < 0,
    )


def target(row, book):
    if not row["present"]:
        return []
    page = book.lookup(row["title"])
    table, _ = t.v.volume.table(book, page)
    by = {q.field: q.ink.digest for q in table.rows}
    return [by[k] for k in (reversed(ORDER) if row["reverse"] else ORDER) if k in by]


def one(x, q, v, book):
    expected = target(q, book)
    same = q["title"] == x["name"]
    assert x["id"] == q["id"] == v["id"] and all(
        v[k] == q[k] for k in ("ordinal", "language", "form", "reverse", "present")
    )
    assert v["group"] == q["language"] + ("-end" if q["reverse"] else "-start")
    assert bool(expected) == v["present"] and v["subject"] == same
    for k, rev in directions(x).items():
        page = x["pages"][1 if rev else 0]
        reply = page["reply"]
        observed = (reply or {}).get("marks", [])
        right = rev == q["reverse"]
        exact = bool(
            same and expected and observed == expected and reply["stop"] == "stop"
        )
        assert v[k] == dict(
            complete=exact,
            heading=same,
            direction=right,
            available=bool(expected),
            missing=not expected,
            readable=bool(expected) and same,
            named_missing=same
            and not expected
            and page["status"] == "missing"
            and not observed,
            false_picture=not expected and bool(observed),
            order_missed=bool(expected) and same and not right,
            other_missed=bool(expected) and same and right and not exact,
            reverse=rev,
        )


def verify(arrays, stats, seed):
    times = 0
    for d, items in [
        (stats["all"], arrays),
        (stats["in_book"], [x for x in arrays if x["present"]]),
        *(
            (z, [x for x in arrays if x["group"] == group])
            for group, z in stats["split"].items()
        ),
    ]:
        assert d["n"] == len(items)
        for method in s.METHODS:
            assert d[method] == {
                k: sum(row[method][k] for row in items) for k in items[0][method]
            }
    selected = [x for x in arrays if x["present"]]
    for method in s.METHODS:
        n = Counter(x["ordinal"] for x in selected if x[method]["complete"])
        assert list(n.values()).count(4) == stats["all_four"][method]
    for key in ("ordinal", "form"):
        units = sorted(set(x[key] for x in selected))
        r = stats["paired"][key]
        size = len(units)
        assert size == r["units"]
        rand = np.random.default_rng(seed).integers(0, size, size=(10000, size))
        counts = np.stack([np.bincount(row, minlength=size) for row in rand])
        assert c.digest(rand.astype("<i8").tobytes()) == r["draws_sha256"]
        index = [units.index(x[key]) for x in selected]
        lengths = counts @ np.bincount(index)
        for pair, w in r["comparisons"].items():
            a, b = pair.split("-")
            deltas = [int(x[a]["complete"]) - int(x[b]["complete"]) for x in selected]
            assert [deltas.count(t) for t in (1, -1)] == [w["gain"], w["loss"]]
            assert sum(deltas) / len(index) == w["difference"]
            aggregate = np.bincount(index, weights=deltas).astype(np.int64)
            sample = counts @ aggregate / lengths
            assert np.allclose(
                np.quantile(sample, [0.025, 0.975]),
                [w["low"], w["high"]],
                rtol=0,
                atol=1e-14,
            )
            times += 1
    return times


def main(pin):
    now = s.start("recount")
    score, b = s.load("grade", pin)
    _, b1, data, _, info = grade.closure(score["seal"])
    assert b1.items() <= b.items()
    checks = {}
    for j, (name, n) in enumerate(s.SAMPLES.items()):
        fn = name + "-grade.jsonl.gz"
        arr = list(c.consume(s.W / fn, score["files"][fn]))
        assert len(arr) == n
        shots = {x["id"]: x for x in s.outputs(name, data)}
        with s.edition(name) as book:
            docs = (row for row, _ in grade.examples(name, book, info))
            for r, q in zip(arr, docs, strict=True):
                one(shots.pop(q["id"]), q, r, book)
        assert not shots
        report = score["results"][name]
        sets = {"local", "single"}
        for a, key in product(sorted(sets), ["ordinal", "form"]):
            assert "cross-" + a in report["paired"][key]["comparisons"]
        checks[name] = dict(answers=n * 3, intervals=verify(arr, report, 1200448 + j))

    def pass_for(k):
        for r in score["results"].values():
            if (
                min(x["comparisons"]["cross-" + k]["low"] for x in r["paired"].values())
                <= 0
            ):
                return False
            if (
                k == "local"
                and min(
                    x["cross"]["complete"] - x[k]["complete"]
                    for x in r["split"].values()
                )
                < 0
            ):
                return False
        return True

    assert score["recommend"] == pass_for("local") and score["crossing"] == pass_for(
        "single"
    )
    s.finish("recount", now, b, grade=pin, checked=checks, passed=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
