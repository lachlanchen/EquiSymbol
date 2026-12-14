"""Independently account for physical-picture grouping and all updates, without inference."""

from collections import Counter
from hashlib import sha256
from time import perf_counter
import sys

import numpy as np
from safetensors.numpy import load_file
from research import audit_stream_pens as original
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

ROOT = original.DOCUMENT / "whole-ink"
LOCAL = original.LOCAL / "whole-ink"


def grouping(pin):
    assert sha(ROOT / "atlas.json") == pin
    report = read(ROOT / "atlas.json")
    assert sha(ROOT / "counts.json") == report["source"]
    counts = read(ROOT / "counts.json")
    assert sha(LOCAL / "first.npy") == counts["sha256"]
    assert sha(LOCAL / "teacher.safetensors") == report["teacher"]
    assert sha(LOCAL / "paint.u8") == report["atlas"]
    n = np.load(LOCAL / "first.npy", allow_pickle=False)
    bank = load_file(LOCAL / "teacher.safetensors")
    names = bank["labels"]
    weights = bank["counts"]
    reverse = bank["unambiguous"]
    ink = np.fromfile(LOCAL / "paint.u8", dtype=np.uint8).reshape(-1, 256)
    assert len(ink) == report["shapes"] == len(weights) == len(reverse)
    assert names.shape == n.shape and int(n.sum()) == report["exposure"] == counts["drawn"]
    assert (names >= 0).sum() == report["labels"] and n[names < 0].sum() == 0
    assert names.min() == -1 and names.max() < len(ink)
    aliases = Counter()
    frequencies = Counter()
    for k in np.flatnonzero(names >= 0):
        i = names[k]
        if k == reverse[i]:
            assert aliases[i] == 0
        elif reverse[i] >= 0:
            raise ArithmeticError("An ambiguous picture received a name")
        aliases[i] += 1
        frequencies[i] += int(n[k])
    order = []
    for i, g in enumerate(ink):
        assert frequencies[i] == weights[i]
        assert aliases[i] > 0 and (aliases[i] > 1) == (reverse[i] < 0)
        order.append((-frequencies[i], sha256(g.tobytes()).digest()))
    assert order == sorted(order) and len({v[1] for v in order}) == len(ink)
    assert sum(x > 1 for x in aliases.values()) == report["collisions"]
    return dict(
        pictures=len(ink),
        labels=sum(aliases.values()),
        ambiguous=report["collisions"],
        largest_alias=max(aliases.values()),
        draws=sum(frequencies.values()),
        size=ink.nbytes,
    )


def main(pin):
    clock = perf_counter()
    root = cpu()
    out = ROOT / "fit-audit.json"
    if out.exists() or not __debug__ or sha(ROOT / "fit.json") != pin:
        raise ValueError("Authenticated new training receipt required")
    fit = read(ROOT / "fit.json")
    assert sha(ROOT / "schedule.json") == fit["schedule"] and sha(ROOT / "curve.json") == fit["curve"]
    plan, curve = read(ROOT / "schedule.json"), read(ROOT / "curve.json")
    for key in (
        "arm",
        "design",
        "sheet",
        "atlas",
        "encoder",
        "batches",
        "parameters",
        "initial_seed",
        "replay",
        "control",
    ):
        assert fit[key] == plan[key]
    assert fit["arm"] == "whole" and sha(ROOT / "design.md") == fit["design"]
    assert fit["parameters"]["total"] == 544774 and fit["parameters"]["palette"] == 50688
    assert fit["reader_parameters_during_fit"] == 0 and all(sha(k) == v for k, v in plan["code"].items())
    assert sha(original.DOCUMENT / "batches.json") == fit["batches"]
    views, total = original.collect(read(original.DOCUMENT / "batches.json"), plan["selection"])
    assert total == fit["corpus"] and curve["schedule"] == fit["schedule"]
    results = original.weights(LOCAL / "training", fit, curve)
    for row in curve["batches"]:
        y = row["train"]["observations"]
        assert y["labels"] == y["supported"] >= y["first"] >= y["path"] >= y["path_and_gate"] >= 0
        assert 0 <= y["matched"] <= y["gates"] <= y["valid"]
        y["accurate_steps"] = y["matched"]
    observations, meter = original.accounting(fit, curve, plan)
    base = original.DOCUMENT / "reciprocal" / "tied"
    assert sha(base / "fit.json") == fit["control"]
    assert sha(base / "schedule.json") == read(base / "fit.json")["schedule"]
    control = read(base / "schedule.json")
    same = all(
        control[k] == plan[k]
        for k in (
            "rows",
            "updates",
            "seed",
            "initial_seed",
            "peak",
            "optimizer",
            "clip",
            "checks",
            "retained",
            "dtype",
        )
    )
    assert same == plan["selection"]["matched"]
    if same:
        assert read(base / "fit.json")["corpus"] == total
    dictionary = grouping(fit["atlas"])
    cost = receipt(root, clock)
    assert cost["swap_bytes"] == 0 and cost["seconds"] < 5400
    write(
        out,
        dict(
            fit=pin,
            arm=fit["arm"],
            targets=dictionary,
            terminal=results,
            exposure=views,
            observed=observations,
            totals=total,
            same_schedule=same,
            measurement_intervals=meter,
            source=sha(__file__),
            accounting=sha(original.SOURCE),
            cost=cost,
        ),
    )
    print(sha(out), same, observations, results, meter)


if __name__ == "__main__":
    main(*sys.argv[1:])
