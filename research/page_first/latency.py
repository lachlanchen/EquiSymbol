"""Replay the complete cut ledger, then transfer sensitivity and recorded costs."""

from contextlib import ExitStack
from time import perf_counter
from zipfile import ZipFile
import sys
import cv2
from research.stream_exam_kit import load_rows
from research.stream_legend import write, sha
from research.evidence_geometry import requests as q
from research.glyph_law.inputs import bounds, receipt
from research.page_inquiries import runtime as m, observe as orig, generator as gen, grade as prev, stops
from . import measure as obs, inputs as c, emit, grade

from research.reading_schedule import grade as baseline
from research.question_change import paths as d
import numpy as np

OUT = c.PUBLIC / "latency.json"


def confirm(kind, rows, sweeps, docs, arm):
    table = prev.confirm(kind, rows, sweeps, docs, arm)
    for r in rows + sweeps:
        length = r["ns"]
        assert length["first"] == length["opening"] + length["query"]
        assert min(length["opening"], length["query"]) > 0
    for v in q.r.VIEWS:
        records = table["bilingual"][v]
        indices = {
            i
            for i, row in enumerate(rows)
            if row["key"] in q.r.BILINGUAL and row["format"] == v and row["clock"]
        }
        measured = [r for r in sweeps if r["index"] in indices]
        assert len(measured) == records["sessions"] * 3
        for name in ("opening", "query"):
            ns = [r["ns"][name] for r in measured]
            passes = [sum(v["ns"][name] for v in measured if v["sweep"] == i) / 1e9 for i in range(3)]
            records[name] = dict(
                ms=float(np.median(ns) * 1e-6),
                p95_ms=float(np.percentile(ns, 95) * 1e-6),
                passes=passes,
                median_pass_seconds=float(np.median(passes)),
            )
    return table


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


def outcome(prior, schedule, x, clock, images, borrowed):
    ledger = d.read(c.PUBLIC / "decision.json", x["bindings"]["trial"])
    data = d.read(grade.output("fresh"), ledger["fresh"])
    name = x["bindings"]["arm"]
    size = x["inventory"]["total"]
    generator = borrowed["parameters"]["learned"]
    device = prev.energy(x)["device"]
    assert generator == 2_127_532_032 and size == 18_744_668
    assert schedule["bindings"]["prior"] == sha(prev.OUT)
    assert prior["bindings"]["qwen"] == sha(gen.OUT)
    assert prior["decision"]["quality"] and prior["decision"]["same_device"]
    devices = {z["device"] for z in [*prior["energy"].values(), schedule["energy"], prev.energy(x)]}
    assert devices == {device}
    checks = x["comparisons"]
    equivalent = checks["equivalent"] == checks["calls"] == checks["raw"] == 1428
    verified = x["repeat"] == x["timed"] == 384
    refs = prior["timing"] | dict(schedule=schedule["timing"])
    folder = obs.files("retained")[1]
    watches = dict(
        qwen=list(load_rows(gen.TIMES, borrowed["samples"])),
        retained=list(load_rows(folder / "sweeps.gz", x["files"]["sweeps.gz"])),
    )
    sensitivity = stops.contrast(images, watches, q.r.BILINGUAL)
    stats = data["stats"]
    trial = ledger["eligible_for_replay"] == name and ledger["readers"][name]["retained"]
    deployment = trial and equivalent and verified
    by_view = {}
    for v in q.r.VIEWS:
        us = clock["bilingual"][v]
        speed = {
            k: {
                label: {
                    metric: r["bilingual"][v][label][metric] / us[label][metric]
                    for metric in ("ms", "p95_ms", "median_pass_seconds")
                }
                for label in ("first", "second", "total")
            }
            for k, r in refs.items()
        }
        raw = sensitivity[v]["all"]["ratio"]
        assert abs(raw["sum_ns"] - speed["qwen"]["total"]["median_pass_seconds"]) < 1e-9
        assert abs(raw["session_ns"] - speed["qwen"]["total"]["ms"]) < 1e-9
        floor = {
            k: stats["collections"][k]["rates"][f"vs-qwen-{name}-{v}:spelling"]["interval"][0]
            for k in q.r.BILINGUAL
        }
        cutoff = stats["macro"]["bilingual"][f"sensitivity-{name}-{v}:exact"]["interval"][0]
        by_view[v] = dict(speed=speed, spelling_minimum=floor, erasure_lower=cutoff)

    def faster_than(k, threshold):
        return all(
            r["speed"][k]["total"][metric] > threshold
            for r in by_view.values()
            for metric in ("ms", "median_pass_seconds")
        )

    faster = deployment and faster_than("open", 1)
    normalized = faster and all(
        r["erasure_lower"] > 0 and min(r["spelling_minimum"].values()) >= -0.03 for r in by_view.values()
    )
    return dict(
        device=device,
        name=name,
        entries=size,
        ratio=generator / size,
        eligible=trial,
        identical=equivalent,
        stable=verified,
        available=deployment,
        beats_open=faster,
        beats_schedule=deployment and faster_than("schedule", 1),
        matched_hundredfold=normalized and faster_than("qwen", 100),
        views=by_view,
        sensitivity=sensitivity,
    )


def main(pin, ledger, schedule_record):
    t = perf_counter()
    root = bounds(8, False)
    cv2.setNumThreads(1)
    assert __debug__ and not OUT.exists()
    old = d.read(prev.OUT, ledger)
    schedule = d.read(baseline.OUT, schedule_record)
    assert sha(prev.__file__) == old["code"] and sha(baseline.__file__) == schedule["bindings"]["code"]
    assert sha(prev.MARKS) == old["ledger"]
    x = obs.check("retained", pin)
    b = x["bindings"]
    borrowed = gen.checked(old["bindings"]["qwen"])
    older = orig.check("retained", old["bindings"]["retained"])["bindings"]
    assert prev.energy(borrowed) == old["energy"]["qwen"]
    assert older["plan"] == b["plan"]
    assert emit.closed("fresh", b["native"])["bindings"]["history"] == older["native"]
    _, docs = q.inputs(b["plan"])
    answers = obs.prior(b["native"], docs, b["arm"])
    with ExitStack() as stack:
        src = {k: stack.enter_context(ZipFile(emit.archive("fresh", k))) for k in ("answers", "crops")}
        clock = native("retained", x, docs, answers, src)
    images = list(load_rows(gen.SESSIONS, borrowed["sessions"]))
    result = outcome(old, schedule, x, clock, images, borrowed)
    cost = receipt(root, t)
    assert cost["seconds"] < 7200 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            bindings=dict(
                observed=pin,
                prior=ledger,
                schedule=schedule_record,
                code=sha(__file__),
                previous=sha(prev.__file__),
                limits=sha(stops.__file__),
            ),
            decision=result,
            timing=clock,
            energy=prev.energy(x),
            cost=cost,
        ),
    )
    print("terminal", result["available"], result["matched_hundredfold"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
