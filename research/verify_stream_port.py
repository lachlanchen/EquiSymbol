"""Measure the sufficient condition of StreamConcordance.transfer, in exact dyadic units."""

from __future__ import annotations
import sys
from time import perf_counter
import numpy as np
from research.stream_legend import read, sha, write
from research import replay_stream_search as port
from research.stream_exam_kit import load_rows

src = port.src
THEORY = src.PUB.parent.parent.parent / "theory" / "concordance.json"
PROOF = "68031a4426d7788dd4a440f4e9e074ff080f04ce5a2f084744bf94e80544d27b"
SERVING = "411eb2b428da5a66c667f077ac6cf706daf3140d2311450f5aa2dc0f28bea063"
REPORT = src.PUB / "transfer.json"
SCALE = 1 << 149


def units(value):
    """Every finite binary32 is a multiple of 2^-149. Reject hidden extra precision."""
    v = float(value)
    if float(np.float32(v)) != v:
        raise ValueError("Not a saved score")
    n, d = v.as_integer_ratio()
    assert SCALE % d == 0
    return n * (SCALE // d)


def compare(s, r, t):
    gap = abs(s - t)
    drift = abs(s - r)
    return gap, drift, gap > drift, (s >= t) == (r >= t)


def run(pin):
    start = perf_counter()
    cg = src.cpu()
    assert __debug__ and pin == SERVING and sha(port.DOC) == pin
    assert sha(THEORY) == PROOF and not REPORT.exists()
    record = read(port.DOC)
    assert record["release"] == port.PIN == sha(port.emit.FREEZE)
    cfg = src.PUB / "calibration.json"
    assert sha(cfg) == port.app.OPERATING
    policy = read(cfg)["policy"]
    b = read(port.emit.FREEZE)["cases"][port.TEST]
    bank = port.emit.read_scores(port.TEST, port.emit.load_inputs(port.TEST), b)
    expected = {key for key, v in bank.items() if v is not None}
    numbers = {
        mode: dict(queries=0, per_slot=0, unchanged=0, slots=0, slot_proofs=0) for mode in src.MODES
    }
    margins = {mode: [] for mode in src.MODES}
    for q in load_rows(port.LOG, record["rows"]):
        k = q["id"], q["mode"]
        expected.remove(k)
        z = q["result"]
        f = policy[k[1]]
        arm = f["learned"]
        assert q["exact"] and z["learner"] == arm and z["threshold"] == f["thresholds"][arm]
        t = units(z["threshold"])
        u = bank[k][arm]
        s = list(map(units, u))
        r = list(map(units, z["logits"]))
        checks = [compare(x, y, t) for x, y in zip(s, r, strict=True)]
        assert len(s) > 0 and z["positions"] == [i for i, y in enumerate(r) if y >= t]
        gap, drift, proof, same = zip(*checks)
        counter = numbers[k[1]]
        counter["queries"] += 1
        counter["slots"] += len(u)
        counter["slot_proofs"] += sum(proof)
        counter["per_slot"] += int(all(proof))
        counter["unchanged"] += int(all(same))
        margins[k[1]].append((min(gap), max(drift), min(a - b for a, b in zip(gap, drift))))
        assert all(same)
    assert not expected
    for mode, m in numbers.items():
        dist, change, diff = zip(*margins[mode])
        worst = max(change)
        m.update(
            minimum_gap=min(dist) / SCALE,
            worst_drift=worst / SCALE,
            minimum_slack=min(diff) / SCALE,
            per_query=sum(x > y for x, y in zip(dist, change)),
            mode_bound=sum(x > worst for x in dist),
        )
    write(
        REPORT,
        dict(
            release=port.PIN,
            replay=pin,
            theory=PROOF,
            source=sha(__file__),
            results=numbers,
            cost=src.receipt(cg, start),
        ),
    )
    print(numbers, sha(REPORT))


if __name__ == "__main__":
    run(*sys.argv[1:])
