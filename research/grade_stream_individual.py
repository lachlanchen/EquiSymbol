"""No restricted dictionary or folding in the isolated held handwriting and historical comparison."""

from __future__ import annotations
from collections import defaultdict
from hashlib import sha256
import sys
from time import perf_counter
import numpy as np
from research import examine_stream_hands as measure
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

source = measure.source
OUT = source.HERE / "individual.json"
LEDGER = source.LOCAL / "individual-grades.jsonl.gz"
SCRIPT = "research/grade_stream_individual.py"


def score(sequence):
    spellings = np.array([row["expected"] for row in sequence])
    known = spellings >= 0
    trained = np.array([r["in_bank"] for r in sequence])
    _, group, weight = np.unique(
        [r["codepoint"] for r in sequence], return_inverse=True, return_counts=True
    )
    result = dict(
        all=len(sequence),
        covered=int(known.sum()),
        trained=int(trained.sum()),
        types=len(weight),
        ambiguous_views=sum(row["ambiguous"] for row in sequence),
    )
    hits = {}
    for arm in measure.ARMS:
        state = np.array([row["readings"][arm] for row in sequence])
        assert np.isfinite(state).all() and np.all(state[:, 2] >= 0)
        assert np.all((state[:, 1] >= 0) & (state[:, 1] <= 1))
        assert np.all((state[:, 0] >= 0) & (state[:, 0] < 34840)) and np.all(
            state[:, 0].astype(int) == state[:, 0]
        )
        hits[arm] = h = spellings == state[:, 0]
        cut = state[:, 1] >= 0.9
        result[arm] = dict(
            correct=int(h.sum()),
            accuracy=float(h.mean()),
            balanced_accuracy=float((np.bincount(group, weights=h) / weight).mean()),
            trained_correct=int((h & trained).sum()),
            untrained_correct=int((h & ~trained).sum()),
            ties=int((state[:, 2] == 0).sum()),
            high_probability=int(cut.sum()),
            high_probability_correct=int((cut & h).sum()),
        )
    result["changes"] = {
        arm: dict(gain=int((hits["hands"] & ~v).sum()), loss=int((~hits["hands"] & v).sum()))
        for arm, v in hits.items()
        if arm != "hands"
    }
    return result


def compare(pin, material):
    if not pin or sha(measure.OUT) != pin:
        raise ValueError("Seal isolated emissions before accessing labels")
    meta = read(measure.OUT)
    assert meta["script"] == sha(measure.SCRIPT) and meta["inputs"] == source.bindings()
    assert meta["prior"] == sha(measure.test.OUT)
    bank = source.verified(material)
    symbols = {c: i for i, c in enumerate(source.alphabet())}
    training = np.memmap(source.FOLDER / "rows.bin", mode="r", dtype=source.RECORD)
    assert len(training) == bank["records"]
    present = set(np.unique(training["label"]).tolist())
    digest = sha256()
    checked = defaultdict(set)
    addresses = []
    items = []
    for old, (name, i, c, g) in zip(
        load_rows(measure.OUTPUT, meta["ledger"]), measure.samples(True), strict=True
    ):
        assert set(old["readings"]) == set(measure.ARMS)
        assert old["source"] == name and i == old["ordinal"] and len(c) == 1
        a, b, v = source.signature(g, i % 1024 == 0)
        assert old["raw"] == a.hex() and old["camera"] == b.hex()
        digest.update(v)
        addresses.append((a, b))
        checked[b].add(c)
        rank = symbols.get(c, -1)
        items.append(dict(**old, expected=rank, codepoint=ord(c), in_bank=rank in present))
    for r, (_, b) in zip(items, addresses, strict=True):
        r["ambiguous"] = len(checked[b]) > 1
    assert digest.hexdigest() == meta["pixels_sha256"]
    assert len(items) == meta["n"] == 130024
    for j, f in enumerate(("physical", "sensor")):
        values = set(row[j] for row in addresses)
        assert all(bytes(k) not in values for k in training[f])
    assert set(x["source"] for x in items) == set(source.NAMES)
    return items


def main(pin, material):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists() or LEDGER.exists():
        raise ValueError("Preserve first comparison")
    rows = compare(pin, material)
    summaries = {k: score([x for x in rows if x["source"] == k]) for k in source.NAMES}
    history = score([x for x in rows if x["source"] != "EMNIST"])
    assert history["all"] == 13701 and summaries["EMNIST"]["all"] == 116323
    digest = save_rows(LEDGER, rows)
    assert list(load_rows(LEDGER, digest)) == rows
    write(
        OUT,
        dict(
            script=sha(SCRIPT),
            images=pin,
            training=material,
            ledger=digest,
            collections=summaries,
            history=history,
            cost=receipt(cg, t),
        ),
    )
    print("terminal", sha(OUT), [s["hands"]["accuracy"] for s in summaries.values()], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
