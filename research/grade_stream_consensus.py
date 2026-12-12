"""Evaluate camera-only localization, then join the separately chosen material decision."""

import time
import sys
import numpy as np
from research.grade_stream_plate_scale import (
    study,
    difference,
    micro,
    LEDGER,
    REPORT,
    SEED,
    RESULT as SECOND,
    TEMP as BASE_SCORES,
    load_rows,
    save_rows,
    cpu,
    receipt,
    verify,
    write,
    sha,
)
from research.emit_stream_consensus import OUT, TEMP, PANELS, PREVIOUS, restore
from research.grade_stream_series_gate import RESULT as GATE, closed as routing

RESULT = OUT / "result.json"
FIRST = "f917f9fda5434b095eca9080d74de161da9f7f8f9b5ce0e68b187e74805f7551"
PRIOR = "227e3266b1d81b75534931fa74554dd2ccbdf826d8b0dfa82710609e10bdc201"
GUARD = "d5ec0fcd3abce5c8afce80697b31a0d4d4319113effce41db9d9d1ca7cdb31b6"


def scores(gold, items, past, material):
    n = np.asarray([v["camera"]["primary"] for v in items], dtype=np.int64)
    b = np.asarray([v["camera"]["primary"] for v in past], dtype=np.int64)
    accepted = np.array([v["decision"] for v in material])
    admitted = np.array([v["admitted"] for v in items])
    if [r["sample"]["raw"] for r in gold] != [r["key"] for r in material] or [
        r["piece"] for r in past
    ] != [r["piece"] for r in items]:
        raise ValueError("wrong piece order")
    if not np.array_equal(n[:, 0], b[:, 0]):
        raise ValueError("target mismatch")
    full = n.copy()
    joint = accepted & admitted
    full[~joint, 1:] = 0
    eligible = n[:, 0] >= 3
    frequency = float(joint[eligible].mean())
    return dict(
        before=micro(b),
        camera=micro(n),
        paired=difference(n, b),
        gained=int(np.count_nonzero(n[:, 2] > b[:, 2])),
        lost=int(np.count_nonzero(n[:, 2] < b[:, 2])),
        after_both=micro(full),
        material=int(accepted.sum()),
        admitted=int(joint.sum()),
        at_least_three=int(eligible.sum()),
        both_and_three=int((eligible & joint).sum()),
        coverage=frequency,
    )


def run(pin):
    start = time.monotonic()
    cg = cpu()
    if RESULT.exists():
        raise FileExistsError("kept grades")
    info, proposed = restore(pin)
    old = verify(REPORT, FIRST)
    second = verify(SECOND, PRIOR)
    media = verify(GATE, GUARD)
    if second["freeze"] != PREVIOUS or old["ledger"] != sha(LEDGER) or second["old"] != FIRST:
        raise ValueError("deviant comparator")
    material, *_ = routing(media["freeze"])
    prior = list(load_rows(BASE_SCORES / "grades.jsonl.gz", second["rows"]))
    original = list(load_rows(LEDGER, old["ledger"]))
    parts = {}
    rows = []
    for k in PANELS:
        oldpart = [r for r in original if r["part"] == k]
        standard, entries = study(info, k, proposed[k], oldpart)
        comp = scores(proposed[k], entries, [r for r in prior if r["part"] == k], material[k])
        assert (
            comp["before"] == second["parts"][k]["matched"]["primary"]
            and comp["camera"] == standard["matched"]["primary"]
        )
        assert standard["previous"] == old["parts"][k]["results"]["camera"]["primary"]
        parts[k] = dict(lab=standard, scales=comp)
        rows.extend(entries)
        print(k, comp, flush=True)
    better = (
        parts["heji"]["scales"]["paired"]["ci"][0] > -0.02
        and parts["huadong"]["scales"]["paired"]["ci"][0] > 0
    )
    qualified = better and all(p["lab"]["original_criterion"] for p in parts.values())
    auto = (
        qualified
        and media["material_only"]
        and all(p["scales"]["coverage"] >= 0.70 for p in parts.values())
    )
    h = save_rows(TEMP / "grades.jsonl.gz", rows)
    write(
        RESULT,
        dict(
            freeze=pin,
            code=sha(__file__),
            measure=sha("research/grade_stream_plate_scale.py"),
            prior=PRIOR,
            first=FIRST,
            gate=GUARD,
            parts=parts,
            better=better,
            qualified=qualified,
            automatic=auto,
            seed=SEED,
            draws=10000,
            rows=h,
            resources=receipt(cg, start),
        ),
    )
    print(sha(RESULT), better, qualified, auto)


if __name__ == "__main__":
    run(*sys.argv[1:])
