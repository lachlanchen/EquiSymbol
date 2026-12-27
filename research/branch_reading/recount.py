"""Second computation from the original labels, scores, pin checks and clocks."""

from collections import Counter, defaultdict
import sys
from itertools import chain
import numpy as np

from . import study as b, reserve
from .study import c

ORDER = ["shared", "repeat", "full", "reverse", "no_question", "no_passage", "both"]


def reading(meta, proof, raw):
    pred = iter(c.consume(b.W / "predictions.gz", meta["files"]["predictions.gz"]))
    ink = iter(c.consume(b.W / "visual.gz", proof["visual"]))
    questions = c.consume(b.W / "questions.gz", raw["files"]["questions.gz"])
    exact = c.consume(b.W / "private.gz", raw["files"]["private.gz"])
    original = {
        v["id"]: (parts, answer, v) for _, v, parts, answer in reserve.records("test")
    }
    for asked, key in zip(questions, exact, strict=True):
        parts, label, row = original[asked["id"]]
        assert asked == dict(row, fields=parts)
        answers = parts[2:]
        assert (
            answers.count(label) == 1
            and answers[key["index"]] == label
            and key["id"] == row["id"]
        )
        tags = [
            "all",
            row["genre"],
            "present"
            if label.replace(" ", "") in parts[0].replace(" ", "")
            else "absent",
        ]
        log = []
        for face in (0, 1):
            z = next(pred)
            p = next(ink)
            assert z["id"] == p["id"] == row["id"] and p["face"] == z["face"] == face
            vals = {}
            for arm in ORDER:
                d = z["arms"][arm]
                a = np.asarray(d["scores"])
                score = answers if arm != "reverse" else answers[::-1]
                pick = score[int(a.argmax())] if len(a) else None
                assert pick == (None if d["choice"] is None else score[d["choice"]])
                tie = bool(len(a) and np.sum(a.max() == a) > 1)
                assert tie == d["tie"]
                correct = pick == label
                vals[arm] = dict(
                    chosen=pick,
                    correct=correct,
                    strict=correct and p["ink"][arm],
                    tie=tie,
                    finished=len(a) > 0,
                    lost=len(a) > 0 and not p["ink"][arm],
                    charge=d["work"],
                )
            log.append(vals)
        yield row["doc"], tags, log
    assert next(pred, None) is next(ink, None) is None


def recount(subset, ref):
    if not subset:
        assert ref["n"] == 0
        return
    n = len(subset)
    by = defaultdict(list)
    flat = list(chain.from_iterable(pair for _, pair in subset))
    for key, group in subset:
        by[key].append([int(all(a[m]["strict"] for a in group)) for m in ORDER])
    assert ref["articles"] == len(by) and n == ref["n"]
    block = np.array(
        [[len(examples), *np.sum(examples, axis=0)] for examples in by.values()],
        dtype=np.int64,
    )
    assert block.sum(0)[0] == n
    for index, k in enumerate(ORDER):
        data = ref["arms"][k]
        assert data["solved"] == block.sum(0)[index + 1]
        assert data["index_both"] == sum(
            all(a[k]["correct"] for a in g) for _, g in subset
        )
        assert data["ties"] == sum(q[k]["tie"] for q in flat)
        assert data["ink_failures"] == sum(q[k]["lost"] for q in flat)
        assert data["each"] == [
            sum(pair[i][k]["strict"] for _, pair in subset) for i in (0, 1)
        ]
        assert data["work"] == sum(q[k]["charge"] for q in flat)
    for k in ("reverse", "repeat"):
        z = ref["checks"][k]
        matches = [
            v["shared"]["finished"] and v[k]["chosen"] == v["shared"]["chosen"]
            for v in flat
        ]
        ambiguities = [v["shared"]["tie"] or v[k]["tie"] for v in flat]
        assert z["matches"] == sum(matches) and z["clear"] == 2 * n - sum(ambiguities)
        assert z["clear_matches"] == sum(
            m for m, w in zip(matches, ambiguities) if not w
        )
    # Multiplicity-weighted sums of independent article draws.
    rng = np.random.Generator(np.random.PCG64(20270109))
    lines = []
    for _ in range(10000):
        mult = np.bincount(
            rng.integers(len(block), size=len(block)), minlength=len(block)
        )
        v = mult @ block
        lines.append((v[1] - v[2:]) / v[0])
    lower, upper = np.percentile(np.stack(lines), [2.5, 97.5], axis=0)
    for idx, k in enumerate(ORDER[1:]):
        pairs = Counter((int(g[0]), int(g[idx + 1])) for ll in by.values() for g in ll)
        cmp = ref["shared_minus"][k]
        assert [cmp["gains"], cmp["losses"]] == [pairs[1, 0], pairs[0, 1]]
        assert abs(cmp["delta"] - (pairs[1, 0] - pairs[0, 1]) / n) < 1e-12
        assert (
            abs(cmp["ci"][0] - lower[idx]) < 1e-12
            and abs(cmp["ci"][1] - upper[idx]) < 1e-12
        )


def elapsed(clock):
    rows = list(c.consume(b.W / "times.gz", clock["times"]))
    ids = list(dict.fromkeys(r["id"] for r in rows))
    assert len(ids) == 128 and c.digest(c.orjson.dumps(ids)) == clock["roster"]
    ns = np.zeros((128, 3, 3), dtype=np.int64)
    for record in rows:
        ns[
            ids.index(record["id"]), record["pass_index"], ORDER.index(record["mode"])
        ] = record["ns"]
    assert np.all(ns > 0)
    totals = ns.sum(axis=0)
    actual = np.sort(totals, axis=0)[1]
    assert np.array_equal(actual / 1e9, clock["stats"]["median"])
    rng = np.random.Generator(np.random.PCG64(20270109))
    draws = np.array(
        [np.bincount(rng.integers(128, size=128), minlength=128) for _ in range(10000)]
    )
    values = np.sort((draws @ ns.reshape(128, 9)).reshape(-1, 3, 3), axis=1)[:, 1]
    for i, k in enumerate(("repeat", "full"), 1):
        ref = clock["stats"]["intervals"][k]
        assert abs(ref["ratio"] - actual[i] / actual[0]) < 1e-10
        intervals = np.percentile(values[:, i] / values[:, 0], [2.5, 97.5])
        assert np.max(np.abs(intervals - ref["ci"])) < 1e-10
    return len(rows)


def main(pin):
    t, bound = b.begin(
        "recount",
        b.path("result"),
        b.path("seal"),
        b.path("write"),
        b.path("roster"),
        b.path("timing"),
        b.R / "recount.py",
        b.R / "reserve.py",
    )
    d = b.read("result", pin)
    seal = b.read("seal", d["seal"])
    meta = b.read("write", seal["write"])
    clock = b.read("timing", d["timing"])
    assert clock["write"] == seal["write"]
    raw = b.read("roster", meta["roster"])
    c.check(b.W / "grades.gz", d["rows"])
    data = list(reading(meta, seal, raw))
    for name, info in d["sections"].items():
        recount([(doc, g) for doc, tags, g in data if name in tags], info)
    timing = elapsed(clock)
    a = d["sections"]["all"]
    r = d["sections"]["absent"]
    v = a["checks"]
    tests = [
        min(d["sections"][k]["n"] for k in ("m", "d")) >= 256,
        a["arms"]["shared"]["solved"] / len(data) >= 0.5,
        a["shared_minus"]["full"]["ci"][0] > -0.05,
        a["shared_minus"]["no_question"]["ci"][0] > 0,
        a["shared_minus"]["both"]["ci"][0] > 0,
        r["n"] and r["shared_minus"]["no_passage"]["ci"][0] > 0,
        v["repeat"]["matches"] / v["repeat"]["views"] >= 0.999,
        v["reverse"]["clear"]
        and v["reverse"]["clear_matches"] / v["reverse"]["clear"] >= 0.999,
    ]
    assert all(tests) == d["passed"] and len(data) == raw["requests"]
    assert d["faster"] == (clock["stats"]["intervals"]["repeat"]["ci"][0] > 1)
    b.emit(
        "recount",
        t,
        bound,
        result=pin,
        columns=ORDER,
        confirmed=True,
        questions=len(data),
        readings=meta["replies"],
        inference_calls=timing,
        intervals=2 + 6 * sum(v["n"] > 0 for v in d["sections"].values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
