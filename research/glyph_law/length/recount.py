"""Recount two budgets from original event addresses, pixel bytes and paired scores."""

from collections import Counter
from math import fsum
import sys
from time import perf_counter

import numpy as np
from research.glyph_law.length import emit as e, score
from research.glyph_law import translations as base
from research.glyph_law.paths.recount import scores
from research import recount_ilm_external as alternate
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write

DEST = e.PUBLIC / "recount.json"
record = base.grade.gen.record


def pictures(rows, queries, docs, old):
    reader = base.redraw.FeedbackPen().readout
    alphabet = base.grade.gen.tokens.lexicon()
    banks = base.banks()
    counts = Counter()
    original = [
        load_rows(e.saved.raw(e.TASK, k, e.TASK), old[k]["outputs"][e.TASK]["file"]) for k in e.ARMS
    ]
    replies = [load_rows(e.files(k)[1], docs[k]["file"]) for k in e.ARMS]
    for query, row, *raw in zip(queries, rows, *original, *replies, strict=True):
        source = base.grade.gen.page(query).page
        for j, key in enumerate(e.ARMS):
            first, later = raw[j], raw[len(e.ARMS) + j]
            assert query["id"] == first["id"] == later["id"] == row["id"]
            out = row["outputs"]
            item = record.read(source, later["reply"])
            prev = record.read(source, first["reply"])
            if prev.stop == "limit":
                assert len(prev.decisions.events) == 192 < len(item.decisions.events) <= 384
                for m, event in enumerate(prev.decisions.events):
                    v = item.decisions.events[m]
                    assert (event.verb, event.ink, event.begin, event.end) == (
                        v.verb,
                        v.ink,
                        v.begin,
                        v.end,
                    )
                assert prev.cells.cells == item.cells.cells[: len(prev.cells)]
                counts["longer"] += 1
            else:
                assert first == later
                counts["unchanged"] += 1
            assert item.cells.fingerprint == out[key]["ink"]
            projected = base.redraw.native.interpret(item, reader, known=alphabet.known)
            named = []
            unique = []
            valid = True
            for action in item.decisions.events:
                if action.verb == record.DRAW:
                    cell = item.cells.cells[len(named)]
                    assert record.read_bytes(cell) == action.ink
                    names = banks[key][action.ink]
                    assert names
                    unique.append(names[0] if len(names) == 1 else "\ufffc")
                    named.append(projected.names[len(named)])
                    counts["draws"] += 1
                elif action.verb == record.LIFT:
                    for i in range(action.begin, action.end + 1):
                        glyph = item.cells.cells[len(named)]
                        assert glyph == source.positions[i]
                        symbol = alphabet.known(glyph) or "\ufffc"
                        unique.append(symbol)
                        named.append(symbol)
                        counts["lifted"] += 1
                elif action.verb != record.HALT:
                    valid = False
            assert len(named) == len(unique) == len(item.cells)
            ended = "control" if not valid else "eos" if item.stop == "eos" else "cap"
            for name, txt in ((key, named), (key + "_inverse", unique)):
                obs = out[name]["answer"]
                assert obs["id"] == query["id"] and obs["lost"] == 0
                assert (
                    obs["text"] == "".join(txt).strip()
                    and obs["valid"] == valid
                    and obs["stop"] == ended
                )
            assert out[key + "_guard"] == (
                out[key + "_before"] if out[key + "_before"]["period"] else out[key]
            )
    return dict(counts)


def intervals(rows, table, seed, *, n=512, trials=10000):
    rng = np.random.Generator(np.random.PCG64(seed))
    columns = list(table["macro"]["value"])
    values = {}
    drawn = {}
    for source in ("opus", "flores"):
        ids = rng.integers(0, n, (trials, n))

        def look(row, k):
            if k.endswith("_mismatch"):
                return row["outputs"][k.removesuffix("_mismatch")]["grades"]["ended_wrong"]
            return row["outputs"][k]["grades"]["ended_chrf"]

        for lang in ("en", "zh"):
            relevant = [r for r in rows if r["corpus"] == source and r["direction"] == lang]
            key = source + "_" + lang
            values[key] = np.array([[look(r, c) for r in relevant] for c in columns], dtype=float)
            assert values[key].shape == (len(columns), n)
            drawn[key] = np.stack([v[ids].mean(axis=1) for v in values[key]])
    values["macro"] = np.concatenate(
        [(values[k + "_en"] + values[k + "_zh"]) / 2 for k in ("opus", "flores")], axis=1
    )
    drawn["macro"] = sum(drawn.values()) / 4
    count = 0
    drift = 0.0
    for group, v in values.items():
        doc = table[group]
        for i, col in enumerate(columns):
            alternate.compare(fsum(v[i]) / len(v[i]), float(doc["value"][col]))
        for name, r in doc["differences"].items():
            i, j = map(columns.index, name.split("_minus_"))
            delta = v[i] - v[j]
            lo, hi = np.percentile(drawn[group][i] - drawn[group][j], [2.5, 97.5])
            diff = max(
                abs(fsum(delta) / len(delta) - r["mean"]),
                abs(float(lo) - r["lo"]),
                abs(float(hi) - r["hi"]),
            )
            drift = max(diff, drift)
            assert diff < 1e-12
            assert [int((delta > 0).sum()), int((delta < 0).sum()), int((delta == 0).sum())] == [
                r["wins"],
                r["losses"],
                r["ties"],
            ]
            count += 1
    return dict(intervals=count, max_drift=drift)


def main(pin):
    start = perf_counter()
    cg = e.saved.src.bounds(8, False)
    if not pin or sha(score.OUTPUT) != pin or DEST.exists():
        raise ValueError("Expected a new sealed assessment")
    result = read(score.OUTPUT)
    assert result["code"] == sha(score.__file__)
    queries, old, docs = e.check(result["source"])
    original = read(base.RESULT)
    short = list(load_rows(base.LEDGER, original["file"]))
    rows = list(load_rows(score.LEDGER, result["file"]))
    labels = base.targets(queries)
    for a, b in zip(short, rows, strict=True):
        assert a["id"] == b["id"]
        for k in e.ARMS:
            assert a["outputs"][k] == b["outputs"][k + "_before"]
    proof = pictures(rows, queries, docs, old)
    print("replayed", proof, flush=True)
    verified = scores(rows, labels)
    earlier = scores(short, labels)
    summary = intervals(rows, result["estimates"], 8126005)
    prior = intervals(short, original["estimates"], 8125902)
    gates = result["decision"]
    assert (gates["passed"], gates["visual_passed"]) == (
        all(gates["longer"].values()),
        all(gates["visual"].values()),
    )
    cost = e.saved.src.receipt(cg, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        DEST,
        dict(
            pin=pin,
            code=sha(__file__),
            checker=sha(alternate.__file__),
            row_check=sha(sys.modules[scores.__module__].__file__),
            measurements=summary,
            original=prior,
            grades=verified,
            earlier=earlier,
            programs=proof,
            cost=cost,
        ),
    )
    print("terminal", sha(DEST), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
