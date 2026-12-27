"""Recompute positions from ink columns and decisions from the raw evidence."""

from collections import Counter, defaultdict
from itertools import product
import sys
import numpy as np
from research.united_reading import recount as check
from research.ink_span import sheets
from research.whole_intervals import grade as prior
from . import study as a, release as rel, seal
from .study import s, u, b, c, w


def history(sources):
    old = b.read("roster", sources["option"])
    dev = rel.dev.read("roster", sources["dev"])
    test = a.read("roster", sources["logic"])
    by_id = {}
    for dest, name, hashes in [
        (b.W, "private.gz", old),
        (rel.dev.W, "private.gz", dev),
        (a.W, "train.gz", test),
        (a.W, "private.gz", test),
    ]:
        for r in c.consume(dest / name, hashes["files"][name]):
            assert r["id"] not in by_id
            by_id[r["id"]] = r["index"]
    return by_id


def quotes(raw, ledger):
    edition = w.read("result", u.ORIGINALS[0])
    pages, values, *_ = prior.join(edition["closed"])
    stream = iter(seal.unpack(raw, "interval"))
    for p in pages:
        g, i = p["corpus"], p["i"]
        row = next(ledger)
        assert row["doc"] == str(i) and row["section"] == g
        for j, (q, face) in enumerate(product((0, 1), s.STYLES)):
            page, tokens = sheets.form(p["passage"], p["queries"][q], face)
            ink, allowed = check.exact_targets(page, tokens, values[g, i, q])
            record = next(stream)
            assert record["source"] == p["hashes"][q][face]["normal"]
            for arm, r in record["arms"].items():
                left, right = r["span"] or (0, 0)
                answer = check.columns(ink, r["passage"][left:right])
                assert (answer in allowed) == row["views"][j][arm]["exact"]
        yield row
    assert next(stream, None) is None


def selections(raw, proof, ledger):
    gold = history(raw["sources"])
    stream = iter(seal.unpack(raw, "panel"))
    physical = iter(c.consume(a.W / "valid.gz", proof["valid"]))
    for outcome in ledger:
        key = outcome["id"]
        assert gold[key] == outcome["index"]
        for face in range(2):
            row, bitmap = next(stream), next(physical)
            assert key == row["id"] == bitmap["id"] and row["face"] == face
            assert row["section"] == outcome["section"] and row["doc"] == outcome["doc"]
            for name, r in row["arms"].items():
                arm = name.removesuffix("_normal")
                observed = outcome["views"][face][arm]
                y = r["scores"]
                decision = int(np.argmax(y)) if y else None
                if decision is not None and name.endswith("_reverse"):
                    decision = len(y) - 1 - decision
                got = decision == gold[key]
                ok = bitmap["valid"][name]
                assert (decision, got, ok, got and ok) == tuple(
                    observed[k] for k in ["choice", "correct", "ink", "exact"]
                )
        yield outcome
    assert next(stream, None) is next(physical, None) is None


def verify_teacher(batches):
    h = a.read("teacher", batches["teacher"])
    p = a.read("pilot", h["prefix"])
    table = a.read("roster", h["roster"])
    roster = list(c.consume(a.W / "train.gz", table["files"]["train.gz"]))
    rows = list(c.consume(a.W / "pilot.gz", p["file"])) + list(
        c.consume(a.W / "teacher.gz", h["file"])
    )
    assert len(rows) == h["covered"] == p["planned"] and len(rows) >= 4096
    counter = Counter()
    pupil = Counter()
    for j, row in enumerate(rows):
        assert row["id"] == roster[j]["id"] and len(row["sheets"]) == 2 + int(j < 256)
        x, y = [np.asarray(r["scores"]) for r in row["sheets"][:2]]
        # Explicit inverse from the Lean coordinates theorem.
        d = x - y
        q = np.array([np.roll([3, -3, -1, 1], i) @ d / 8 for i in range(4)])
        matched = np.array([(x[i] + y[(i + 1) % 4]) / 2 for i in range(4)])
        for k, z in [
            ("original", x),
            ("rotated", np.roll(y, -1)),
            ("mean", matched),
            ("cycle", q),
        ]:
            hit = int(z.argmax() == roster[j]["index"])
            counter[k] += hit
            if j < 256:
                pupil[k] += hit
    assert all(v["hits"] == counter[k] for k, v in h["measurements"].items())
    assert all(p["measurements"][k]["hits"] == pupil[k] for k in counter)
    expected = (
        4096
        if 10 * max(pupil["cycle"], pupil["mean"]) <= 3 * 256
        or sum(r["seconds"] for r in rows[:256]) * len(roster) / 256 > 11700
        else len(roster)
    )
    assert len(rows) == expected
    return dict(
        training=len(rows), calls=sum(len(r["sheets"]) for r in rows), matches=counter
    )


def main(pin):
    t, bound = a.begin(
        "recount",
        a.R / "seal.py",
        a.R / "recount.py",
        a.path("result"),
        a.R / "grade.py",
        u.R / "recount.py",
        w.R / "grade.py",
        w.path("result"),
        s.R / "sheets.py",
        *rel.code(),
    )
    grade = a.read("result", pin)
    proof, raw = seal.closure(grade["seal"])
    assert grade["seed"] == 20270113 and grade["draws"] == 10000
    ledger = iter(c.consume(a.W / "outcomes.gz", grade["rows"]))
    groups = defaultdict(list)
    checks = Counter()
    for source in (quotes(raw, ledger), selections(raw, proof, ledger)):
        for row in source:
            runs = row["views"]
            flags = {k: all(v[k]["exact"] for v in runs) for k in runs[0]}
            assert flags == row["hits"]
            groups[row["section"]].append((row["doc"], flags))
            checks[row["section"]] += len(flags) * len(runs)
    assert (
        set(groups) == set(grade["sections"])
        and sum(checks.values()) == proof["checked"]
    )
    intervals = 0
    for k, data in groups.items():
        section = grade["sections"][k]
        assert len(data) == section["n"]
        check.verify(
            dict(arms=section["models"], paired=section["paired"]), data, 20270113
        )
        intervals += len(section["paired"])
    ratios = grade["sections"]["test"]
    reversals = Counter()
    for row in c.consume(a.W / "outcomes.gz", grade["rows"]):
        if row["section"] != "test":
            continue
        for view in row["views"]:
            for k in a.ARMS:
                p, q = view[k], view[k + "_reverse"]
                if "complete" == p["stop"] == q["stop"]:
                    reversals[k, "comparable"] += 1
                    reversals[k, "changed"] += int(p["choice"] != q["choice"])
    for k in a.ARMS:
        for field in ("comparable", "changed"):
            assert reversals[k, field] == ratios["models"][k]["order"][field]
    teacher = verify_teacher(a.read("labels", raw["pins"][0]))
    a.emit(
        "recount",
        t,
        bound,
        result=pin,
        teacher=teacher,
        intervals=intervals,
        observations=checks,
        matched=sum(checks.values()),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
