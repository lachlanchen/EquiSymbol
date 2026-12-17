"""Replay the complete cut ledger, then transfer sensitivity and recorded costs."""

from contextlib import ExitStack
from time import perf_counter
from zipfile import ZipFile
import sys
import cv2
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha
from research.evidence_geometry import emit, requests as q
from research.glyph_law.inputs import bounds, receipt
from research.page_inquiries import runtime as m, observe as orig, generator as gen, grade as prev, stops
from . import measure as obs, trial

OUT = trial.PUBLIC / "result.json"
confirm = prev.confirm


def native(kind, x, docs, old, archive):
    _, folder = obs.files(kind)
    a, b, c = obs.FILES
    rows = list(load_rows(folder / a, x["files"][a]))
    sweeps = list(load_rows(folder / b, x["files"][b]))
    with ZipFile(folder / c) as z:
        used = set()

        def get(side, category, key):
            if key is None:
                return None
            if side:
                used.add(key)
            raw = (z if side else archive[category]).read(key)
            assert m.digest(raw) == key
            return raw

        for row in rows + [v["change"] for v in sweeps if not v["verified"]]:
            assert row["comparison"] == [
                orig.traces.equivalent(old[row["id"], row["format"], j], y, get)
                for j, y in enumerate(row["replies"])
            ]
        assert len(used) == len(z.namelist()) and used == set(z.namelist())
    assert obs.tally(rows) == x["comparisons"]
    assert len(rows) == x["sessions"] and len(sweeps) == x["timed"]
    assert x["repeat"] == sum(s["verified"] for s in sweeps)
    return confirm(kind, rows, sweeps, docs, x["bindings"]["arm"])


def decide(old, rec, x, clock):
    inventory = x["inventory"]["total"]
    assert inventory == old["decision"]["entries"]
    assert old["decision"]["same_device"]
    stats = old["conditional_on_original_native"]
    # All comparator clocks and grades stay as published. Only this
    # candidate's sweeps are used for the exact-repeat condition.
    inputs = {**rec, "retained": x}
    totals = {**old["timing"], "retained": clock}
    result = prev.decide(stats, totals, inputs)
    result["repeatable"] = x["timed"] == x["repeat"] == 384
    parity = result["unchanged"] and x["comparisons"]["raw"] == 1428
    assert old["decision"]["unchanged"] and old["decision"]["quality"]
    result["unchanged"] = parity
    for v, d in result["views"].items():
        last = old["timing"]["retained"]["bilingual"][v]
        current = clock["bilingual"][v]
        d["speed"]["original"] = {
            k: {z: last[k][z] / current[k][z] for z in d["speed"]["open"][k]}
            for k in ("first", "second", "total")
        }
    deploy = bool(
        parity
        and result["repeatable"]
        and result["same_device"]
        and all(min(row["saving"].values()) >= 0.2 for row in result["views"].values())
    )
    result["saving"] = deploy
    result["quality"] &= parity
    result["matched_hundredfold"] = bool(
        deploy and result["quality"] and result["ratio"] >= 100 and result["time_threshold"]
    )
    return result


def main(pin, ledger):
    t = perf_counter()
    c = bounds(6, False)
    cv2.setNumThreads(1)
    assert __debug__ and not OUT.exists() and sha(prev.OUT) == ledger
    old = read(prev.OUT)
    assert sha(prev.__file__) == old["code"]
    assert sha(prev.MARKS) == old["ledger"]
    x = obs.check("retained", pin)
    b = x["bindings"]
    pins = old["bindings"]
    records = {k: orig.check(k, pins[k]) for k in m.ARM}
    borrowed = gen.checked(pins["qwen"])
    records["qwen"] = borrowed
    assert old["energy"] == {k: prev.energy(r) for k, r in records.items()}
    assert pins["retained"] == b["original"]
    for k in ("native", "method", "plan", "arm"):
        assert b[k] == records["retained"]["bindings"][k]
    _, docs = q.inputs(b["plan"])
    answers = orig.prior(b["native"], docs, b["arm"])
    with ExitStack() as stack:
        src = {k: stack.enter_context(ZipFile(emit.archive("fresh", k))) for k in ("answers", "crops")}
        clock = native("retained", x, docs, answers, src)
    result = decide(old, records, x, clock)
    images = list(load_rows(gen.SESSIONS, borrowed["sessions"]))
    folder = obs.files("retained")[1]
    times = dict(
        qwen=list(load_rows(gen.TIMES, borrowed["samples"])),
        retained=list(load_rows(folder / "sweeps.gz", x["files"]["sweeps.gz"])),
    )
    sensitivity = stops.contrast(images, times, q.r.BILINGUAL)
    for v, row in result["views"].items():
        assert (
            abs(
                sensitivity[v]["all"]["ratio"]["sum_ns"]
                - row["speed"]["qwen"]["total"]["median_pass_seconds"]
            )
            < 1e-9
        )
    price = receipt(c, t)
    assert price["seconds"] < 2700 and not price["swap_bytes"]
    write(
        OUT,
        dict(
            bindings=dict(observed=pin, prior=ledger, code=sha(__file__), limits=sha(stops.__file__)),
            decision=result,
            timing=clock,
            energy=prev.energy(x),
            sensitivity=sensitivity,
            cost=price,
        ),
    )
    print(
        "terminal",
        result["unchanged"],
        result["repeatable"],
        result["saving"],
        result["matched_hundredfold"],
        sha(OUT),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
