"""Second computation from the original labels, scores, pin checks and clocks."""

from collections import Counter, defaultdict
import sys
from itertools import chain
import numpy as np

from . import study as b, reserve
from .study import c

ORDER = [
    "full",
    "shared",
    "open",
    "relay",
    "predict",
    "silent",
    "no_question",
    "no_passage",
    "reverse",
]
GROUPS = [("predict", k) for k in ORDER + ["first"] if k != "predict"] + [
    ("relay", "open"),
    ("open", "shared"),
    ("open", "full"),
    ("relay", "shared"),
    ("relay", "full"),
]


def safe(t, s):
    """Clear binary denominators, then use the pairwise energy identity."""
    if not t or not s:
        return False
    n = len(t)
    assert n == len(s)
    ratios = [x.as_integer_ratio() for x in [*t, *s]]
    base = max(x[1] for x in ratios)
    values = [i * (base // j) for i, j in ratios]
    a, d = sorted(values[:n])[-2:]
    dif = [p - r for p, r in zip(values[:n], values[n:], strict=True)]
    # n sum_i (d_i-mean)^2 = sum_{i<j}(d_i-d_j)^2
    return n * (d - a) ** 2 > 2 * sum(
        (x - y) ** 2 for i, x in enumerate(dif) for y in dif[:i]
    )


def reading(meta, proof, raw):
    pred = iter(c.consume(b.W / "predictions.gz", meta["files"]["predictions.gz"]))
    ink = iter(c.consume(b.W / "visual.gz", proof["visual"]))
    questions = c.consume(b.W / "questions.gz", raw["files"]["questions.gz"])
    exact = c.consume(b.W / "private.gz", raw["files"]["private.gz"])
    original = {
        v["id"]: (parts, answer, v)
        for _, v, parts, answer in reserve.sources(c.check(b.W / "dev_zh.txt", b.LOGI))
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

        tags = [row["genre"]]
        if row["genre"] in ("d", "m"):
            tags.append("c3")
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
            vals["first"] = dict(strict=label == answers[0])
            vals["predict"]["safe"] = safe(
                z["arms"]["full"]["scores"], z["arms"]["predict"]["scores"]
            )
            vals["reverse"]["safe"] = safe(
                z["arms"]["predict"]["scores"], z["arms"]["reverse"]["scores"][::-1]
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
        by[key].append(
            [int(all(a[m]["strict"] for a in group)) for m in ORDER + ["first"]]
        )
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
    assert block.sum(0)[-1] == ref["first"]
    for k, base in (("reverse", "predict"), ("predict", "full")):
        z = ref["checks"][k]
        valid = [x for x in flat if x[base]["finished"] and x[k]["finished"]]
        unc = [x for x in valid if not (x[base]["tie"] or x[k]["tie"])]
        assert z["matches"] == sum(x[base]["chosen"] == x[k]["chosen"] for x in valid)
        assert z["clear"] == len(unc) and z["compared"] == len(valid)
        assert z["clear_matches"] == sum(
            x[base]["chosen"] == x[k]["chosen"] for x in unc
        )
        assert z["certified"] == sum(x[k]["safe"] for x in valid)
        assert z["ties"] == len(valid) - len(unc)
    rng = np.random.Generator(np.random.PCG64(512053))
    lines = []
    for _ in range(10000):
        mult = np.bincount(
            rng.integers(len(block), size=len(block)), minlength=len(block)
        )
        v = mult @ block
        lines.append(v[1:] / v[0])
    matrix = np.stack(lines, axis=1)
    ids = ORDER + ["first"]
    for arm, control in GROUPS:
        i, j = ids.index(arm), ids.index(control)
        counts = Counter((g[i], g[j]) for vals in by.values() for g in vals)
        ref_diff = ref["contrasts"][arm + "-" + control]
        assert counts[1, 0] == ref_diff["gains"] and counts[0, 1] == ref_diff["losses"]
        assert abs(ref_diff["delta"] - (counts[1, 0] - counts[0, 1]) / n) < 1e-12
        ci = np.percentile(matrix[i] - matrix[j], [2.5, 97.5])
        assert np.max(np.abs(ci - ref_diff["ci"])) < 1e-12


def elapsed(clock):
    rows = list(c.consume(b.W / "times.gz", clock["times"]))
    ids = list(dict.fromkeys(r["id"] for r in rows))
    assert len(ids) == 128 and c.digest(c.orjson.dumps(ids)) == clock["roster"]
    ns = np.zeros((128, 3, 5), dtype=np.int64)
    for record in rows:
        ns[
            ids.index(record["id"]), record["pass_index"], ORDER.index(record["mode"])
        ] = record["ns"]
    assert np.all(ns > 0)
    totals = ns.sum(axis=0)
    actual = np.sort(totals, axis=0)[1]
    assert np.array_equal(actual / 1e9, clock["stats"]["median"])
    rng = np.random.Generator(np.random.PCG64(512053))
    draws = np.array(
        [np.bincount(rng.integers(128, size=128), minlength=128) for _ in range(10000)]
    )
    values = np.sort((draws @ ns.reshape(128, 15)).reshape(-1, 3, 5), axis=1)[:, 1]
    for i, k in enumerate(ORDER[1:5], 1):
        ref = clock["stats"]["intervals"][k]
        assert abs(ref["ratio"] - actual[0] / actual[i]) < 1e-10
        intervals = np.percentile(values[:, 0] / values[:, i], [2.5, 97.5])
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
    assert d["seed"] == 512053 and d["draws"] == 10000
    assert len(data) == raw["questions"] and meta["replies"] == len(data) * 18
    passed = []
    for name in ["c3", "logic"]:
        a = d["sections"][name]
        cmp = a["contrasts"]
        photo = a["checks"]["reverse"]
        primary = [
            cmp["predict-full"]["ci"][0] > -0.03,
            cmp["predict-shared"]["ci"][0] > 0,
        ]
        if name == "logic":
            primary.extend([a["n"] >= 100, cmp["predict-first"]["ci"][0] > 0])
        else:
            primary.extend(
                [
                    a["arms"]["predict"]["solved"] / a["n"] > 0.5,
                    min(d["sections"][g]["n"] for g in ("d", "m")) >= 256,
                ]
            )
        controls = [
            photo["clear_matches"] / max(1, photo["clear"]) > 0.999,
            min(cmp["predict-no_question"]["ci"][0], cmp["predict-no_passage"]["ci"][0])
            > 0,
        ]
        assert d["tests"][name]["passed"] == all(primary)
        assert d["tests"][name]["usable"] == all(primary + controls)
        assert d["tests"][name]["predictive_gain"] == (
            cmp["predict-relay"]["ci"][0] > 0
        )
        passed.append(all(primary + controls))
    assert all(passed) == d["passed"]
    assert d["faster"] == {
        k: v["ci"][0] > 1 for k, v in clock["stats"]["intervals"].items()
    }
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
        intervals=4 + len(GROUPS) * sum(v["n"] > 0 for v in d["sections"].values()),
        integer_tests=4 * len(data),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
