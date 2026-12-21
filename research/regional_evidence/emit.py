"""Freeze decisions on the existing paired photographs before scoring."""

import sys
from time import perf_counter_ns
from collections import defaultdict
import numpy as np
from equisymbol.visual_dialogue import regional_evidence as e, answer_region as r
from research.answer_region import study as old, seal, source, emit
from research.visual_dialogue import common as c
from . import study as s

LEDGER = "estimates.jsonl.gz"


def archive():
    closed = seal.archive(s.OUTPUT)
    previous = old.read("fit", closed["fit"])
    if previous["record"] != s.RECORD:
        raise ValueError("Different training data")
    _, _, inputs = source.sources(closed["source"])
    weights = r.coefficients(c.check(old.WEIGHT, previous["weights"]))
    return closed, inputs, weights


def recordings(closed, inputs):
    rows = iter(seal.content(closed))
    seen = 0
    for part in closed["parts"]:
        k = emit.name(part["first"]) + ".bin"
        with (old.W / k).open("rb") as blob:
            for _ in range(part["photos"]):
                rec = next(rows)
                src = inputs[seen]
                hw = tuple(src["grid"])
                if rec["ordinal"] != seen or any(
                    rec[key] != src[key] for key in ("rgb", "grid", "print")
                ):
                    raise ValueError("Changed alignment")
                for phase in s.FRAMES:
                    line = rec["views"][phase]
                    if blob.tell() != line["offset"] or line["question"] != (
                        src["donor"] if phase == "exchanged" else seen
                    ):
                        raise ValueError("Changed observation address")
                    raw = blob.read(4 * r.HEADS * hw[0] * hw[1])
                    if c.digest(raw) != line["observation"]:
                        raise ValueError("Corrupt sensor")
                    obs = np.frombuffer(raw, "<f2").reshape(2, -1, r.HEADS)
                    yield seen, src, phase, line, obs
                seen += 1
            if blob.read(1):
                raise ValueError("Unclaimed tail")
    if seen != s.VALID or next(rows, None) is not None:
        raise ValueError("Incomplete records")


def store(cells):
    return dict(mask=np.packbits(cells).tobytes().hex(), selected=int(cells.sum()))


def hexdata(values, kind):
    return values.astype(kind, copy=False).tobytes().hex()


def predict(models, params, obs, hw, size):
    times = {}
    then = perf_counter_ns()
    a = e.prepare(obs, hw)
    times["prepare"] = perf_counter_ns() - then
    gates, logits = {}, {}
    for mode in e.MODES:
        start = perf_counter_ns()
        v = e.logit(models[mode], a, hw)
        gates[mode] = e.decide(v, mode, size)
        times[mode] = perf_counter_ns() - start
        logits[mode] = v
        if mode.endswith("_area"):
            alt = mode.replace("_area", "_ratio")
            start = perf_counter_ns()
            gates[alt] = e.decide(v, alt, size)
            times[alt] = perf_counter_ns() - start
    start = perf_counter_ns()
    u = r.solve(obs, hw, params["after"], "after")
    gates["after"] = u.mask
    times["after"] = perf_counter_ns() - start
    start = perf_counter_ns()
    gates["after_ratio"] = e.estimated(e.geometry(size, hw), u.probability)
    times["after_ratio"] = perf_counter_ns() - start
    start = perf_counter_ns()
    gates["paired"] = r.solve(obs, hw, params["paired"], "paired").mask
    times["paired"] = perf_counter_ns() - start
    return gates, logits, u.probability, times


def estimates(archive, inputs, models, weights, times):
    for i, src, phase, row, obs in recordings(archive, inputs):
        hw = tuple(src["grid"])
        maps, logits, after, ns = predict(models, weights, obs, hw, src["size"])
        if set(maps) != set(e.VARIANTS) or any(
            not np.array_equal(maps[k], seal.unpack(row["regions"][k], hw))
            for k in ("after", "paired")
        ):
            raise ValueError("Original prediction changed")
        out = dict(
            ordinal=i,
            view=phase,
            grid=hw,
            image=src["rgb"],
            size=src["size"],
            question=row["question"],
            packet=row["packet"],
            observation=row["observation"],
            masks={k: store(v) for k, v in maps.items()},
            logits={k: hexdata(v, "<f4") for k, v in logits.items()},
            after=hexdata(after, "<f8"),
            ns=ns,
        )
        for k, t in ns.items():
            times[k].append(t)
        if phase == "typed" and (i + 1) % 128 == 0:
            print("photos", i + 1, flush=True)
        yield out


def elapsed(ns):
    a = np.asarray(ns) * 1e-9
    return dict(
        count=len(ns),
        total_s=float(a.sum()),
        median_ms=float(np.median(a) * 1e3),
        p95_ms=float(np.quantile(a, 0.95) * 1e3),
    )


def main(pin):
    start = s.start("emit")
    models = s.trained(pin, True)
    oldout, inputs, weights = archive()
    bound = s.bind(
        "emit",
        s.path("fit"),
        old.path("emit"),
        old.path("fit"),
        old.R / "seal.py",
        old.R / "emit.py",
        old.WEIGHT,
        *(s.weight(m) for m in e.MODES),
    )
    times = defaultdict(list)
    sha = c.rows(s.W / LEDGER, estimates(oldout, inputs, models, weights, times))
    if any(len(t) != s.VALID * 3 for t in times.values()):
        raise ValueError("Missing predictions")
    timing = {k: elapsed(t) for k, t in times.items()}
    for m in e.NEW:
        parent = m.replace("_ratio", "_area")
        ns = np.add(times["prepare"], times[parent])
        if parent != m:
            ns += np.array(times[m])
        timing[m + "_with_prepare"] = elapsed(ns)
    s.release(
        "emit",
        start,
        bound,
        fit=pin,
        observations=s.OUTPUT,
        source=oldout["source"],
        ledger=sha,
        calls=3 * s.VALID,
        photos=len(inputs),
        timing=timing,
        masks=3 * s.VALID * len(e.VARIANTS),
        bytes=(s.W / LEDGER).stat().st_size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
