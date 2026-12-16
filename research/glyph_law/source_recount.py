"""Independent scalar program replay, then a count-weighted bootstrap on the saved tables."""

from math import fsum, isfinite
from time import perf_counter
import sys
import numpy as np

from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.glyph_law import source as s, source_scores as scorer

ORDER = ("dense", "shared", "detached", "displaced", "ahead")
VERIFY = s.PUBLIC / "recount.json"


def measure(unit, values):
    """Reconstruct scores in decision order, including one terminal event."""
    n = 2
    direct = []
    swapped = []
    for j, answer in enumerate(unit["targets"]):
        n += len(answer["program"])
        for k in range(2):
            vector = values[2 * j + k]
            assert len(vector["ink"]) == len(answer["program"]) == len(vector["action"]) - 1
            append = (direct if k == j else swapped).append
            for i, p in enumerate(vector["ink"]):
                append(p + vector["action"][i])
            append(vector["action"][-1])
    x, y = fsum(direct), fsum(swapped)
    diff = y - x
    return (x / n, diff / n, n, int(diff > 0.0001), int(abs(diff) <= 0.0001), int(diff < -0.0001), x, y)


def rebuild(rows, document):
    errors = []

    def close(a, b):
        d = abs(a - b)
        if not isfinite(d) or d > 1e-8:
            raise AssertionError("Score discrepancy")
        errors.append(d)

    rng = np.random.Generator(np.random.PCG64(8126097))
    totals = {a: np.zeros((10001, 2)) for a in ORDER}

    def check(panel, vectors):
        def match(v, d):
            for j, metric in enumerate(("loss", "gain")):
                numbers = v[:, j]
                close(d[metric]["point"], numbers[0])
                bounds = np.percentile(numbers[1:], [2.5, 97.5])
                close(d[metric]["lower"], bounds[0])
                close(d[metric]["upper"], bounds[1])

        for a in ORDER:
            match(vectors[a], panel["models"][a])
        for key in (
            "shared_minus_dense",
            "ahead_minus_detached",
            "ahead_minus_displaced",
            "ahead_minus_shared",
        ):
            a, b = key.split("_minus_")
            match(vectors[a] - vectors[b], panel["contrasts"][key])

    for corpus in ("opus", "flores"):
        n = len(rows[corpus, "en"]["dense"])
        sample = rng.integers(n, size=(10000, n))
        freq = np.ones((10001, n))
        freq[1:] = 0
        np.add.at(freq[1:], (np.arange(10000)[:, None], sample), 1.0)
        assert np.all(freq.sum(axis=1) == n)
        for lang in ("en", "zh"):
            key = corpus + "_" + lang
            vectors = {}
            for arm in ORDER:
                vals = rows[corpus, lang][arm]
                target = document["groups"][key][arm]
                total = target["totals"]
                assert len(vals) == n == target["units"]
                assert [sum(x[i] for x in vals) for i in (2, 3, 4, 5)] == [
                    total[k] for k in ("decisions", "correct", "tie", "wrong")
                ]
                for j, k in ((6, "own_bits"), (7, "other_bits")):
                    close(fsum(x[j] for x in vals) / total["decisions"], total[k] / total["decisions"])
                scores = freq @ np.asarray(vals)[:, :2] / n
                vectors[arm] = scores
                totals[arm] += scores / 4
            check(document["strata"][key], vectors)
    check(document["macro"], totals)
    passed = {
        a: all(document["strata"][key]["models"][a]["gain"]["lower"] > 0 for key in document["strata"])
        for a in ORDER
    }
    assert document["association"] == passed
    for x in ("detached", "displaced"):
        contrast = document["macro"]["contrasts"]["ahead_minus_" + x]
        assert document["ahead_vs"][x] == (
            contrast["gain"]["lower"] > 0 and contrast["loss"]["point"] <= 0
        )
    assert document["ahead_passes"] == all(document["ahead_vs"].values())
    return dict(checks=len(errors), max_absolute_error=max(errors), intervals=90)


def main(pin):
    start = perf_counter()
    cg = s.src.bounds(8, False)
    if not pin or VERIFY.exists() or sha(scorer.RESULT) != pin:
        raise ValueError("Supply the unchanged comparison")
    doc = read(scorer.RESULT)
    auth = doc["binding"]
    assert (
        doc["code"] == sha(scorer.__file__)
        and doc["seed"] == 8126097
        and doc["draws"] == 10000
        and doc["tie"] == 0.0001
    )
    inputs = s.qualify(auth["original"], auth["future"], auth["freeze"])
    assert inputs[-1] == auth
    blocks, stats = s.prepared(inputs)
    assert stats == doc["counts"]
    rows = {k: {} for k in blocks}
    decisions = 0
    for a in ORDER:
        assert doc["pins"][a] == sha(s.record(a))
        receipt = read(s.record(a))
        assert receipt["arm"] == a and receipt["binding"] == auth
        it = iter(load_rows(s.archive(a), receipt["file"]))
        for group, units in blocks.items():
            scores = []
            for u in units:
                r = next(it)
                values = r.pop("costs")
                assert r == u and len(values) == 4
                v = measure(u, values)
                scores.append(v)
                decisions += v[2] * 2
            rows[group][a] = scores
        assert next(it, None) is None
    rec = rebuild(rows, doc)
    used = s.src.receipt(cg, start)
    assert used["seconds"] < 3600 and not used["swap_bytes"]
    write(
        VERIFY,
        dict(
            source=pin,
            code=sha(__file__),
            programs=4 * len(ORDER) * sum(map(len, blocks.values())),
            decisions=decisions,
            **rec,
            cost=used,
        ),
    )
    print("terminal", sha(VERIFY), decisions, rec, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
