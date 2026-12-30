"""Record original synchronized English answer paths without reading grades."""

import cProfile
import os
from pathlib import Path
import pstats
import statistics as st
from time import perf_counter_ns
import torch
from research.quick_reading import measure as q
from research.quick_reading import study as old
from research.visual_dialogue import common as c

FILE = "d50e080f96bb676cc70edbc9091a3c71eb3aece1035caf7b9023a985dcef2119"
PLAN = "8989184303bcd3ff4fb00347ee82a3dc511997526a56b1697b4d18f98c5e88ff"
BASE = c.BASE / "reading-path"
PRIVATE = c.HOME / "reading-path"
FOLDER = Path("research/reading_path")


def configure(file):
    os.umask(0o077)
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and not (BASE / file).exists()
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not PRIVATE.is_symlink() and not PRIVATE.stat().st_mode & 0o077
    original = old.read("gpu", FILE)
    ref = old.old.read("lines", old.REFERENCE)
    bind = c.pins(
        [
            c.check(BASE / "protocol.md", PLAN),
            FOLDER / "trace.py",
            c.check(old.A / "gpu.json", FILE),
            *original["bindings"],
        ]
    )
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized() and torch.cuda.device_count() == 1
    assert "4090" in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(0.90, 0)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    tasks, data = q.original.queries(ref["render"])
    control = list(c.consume(old.W / original["file"], original["sha"]))
    chosen = [
        r
        for r in control
        if r["arm"] == "indexed" and r["rep"] == 0 and r["view"] in old.VIEWS
    ]
    compare = {x["call"]: x for b in chosen for x in b["calls"]}
    assert len(compare) == 960
    assert {q.stamp(j) for k in old.VIEWS for j in tasks[k]} == set(compare)
    return t, bind, tasks, data, compare


FIELDS = ("output", "details", "probability", "length", "inserted")


def evidence(rec):
    return {k: rec.get(k) for k in FIELDS}


def verify(row, saved, control):
    actual = q.replay(saved, False)
    a = q.stamp(row)
    assert evidence(actual) == evidence(control[a]), a
    return q.stamp(evidence(actual))


def timed_call(reader, p, qraw, split, profile=None):
    parts = []

    def tick():
        torch.cuda.synchronize()
        parts.append(perf_counter_ns())

    tick()
    if profile is not None:
        profile.enable()
    try:
        if split:
            sheet = reader.read(p)
            tick()
            qs = reader.read(qraw)
            tick()
            view = reader.open(sheet)
            step = view.ask(qs)
            tick()
            cut, projected = step.output.packets()
            assert step.turns == 1 and not step.previous
            text = None if projected.unidentified else "".join(projected.characters)
            saved = (
                dict(
                    text=text,
                    stop="complete",
                    raw=c.digest(cut.payload),
                    reading=c.digest(projected.payload),
                ),
                (step, view),
            )
        else:
            saved = q.through(reader, p, qraw)
    except ValueError as e:
        saved = (dict(stop="unavailable", message=str(e), text=None), None)
    tick()
    if profile is not None:
        profile.disable()
    return saved, [b - a for a, b in zip(parts, parts[1:])]


def stats(seq):
    return dict(n=len(seq), sum_ns=sum(seq), median_ns=st.median(seq), max_ns=max(seq))


def functions(profile):
    p = pstats.Stats(profile)
    data = []
    for (file, line, name), (nw, n, total, cum, _) in p.stats.items():
        if "/" in name or len(name) > 90:
            continue
        data.append(
            dict(
                file=Path(file).name,
                line=line,
                name=name,
                calls=n,
                own=total,
                cumulative=cum,
            )
        )
    return {k: sorted(data, key=lambda x: -x[k])[:60] for k in ("own", "cumulative")}


def main():
    t, bind, tasks, data, control = configure("trace.json")
    chosen = q.partition(tasks, True)[0]["intact"]
    assert len(chosen) == 64 and len(tasks["warm"]) == 4
    core, base = q.images.native("cuda:0", True)
    reader = q.Reader(core, base.sensor, indexed=True)
    q.run(tasks["warm"], data, reader, True, extract=False)
    timing = {}
    prof = cProfile.Profile()
    rows = {}
    for part in ("whole", "split", "profile"):
        readings = []
        for row in chosen:
            saved, times = timed_call(
                reader,
                data[row["page"]],
                data[row["question"]],
                part == "split",
                prof if part == "profile" else None,
            )
            readings.append(
                dict(request=q.stamp(row), digest=verify(row, saved, control), ns=times)
            )
        rows[part] = readings
        if part == "split":
            valid = [r["ns"] for r in readings if len(r["ns"]) == 4]
            assert valid
            timing[part] = {
                k: stats(list(v))
                for k, v in zip(
                    ["page", "question", "reader", "return"], zip(*valid), strict=True
                )
            }
        timing[part + "_total"] = stats([sum(r["ns"]) for r in readings])
        print(part, len(readings), timing[part + "_total"]["sum_ns"] * 1e-9, flush=True)
    pin = c.rows(PRIVATE / "trace.jsonl.gz", [rows])
    peak = torch.cuda.max_memory_allocated()
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and peak < 22 << 30 and cost["wall_s"] < 1200
    c.verify(bind)
    print(
        "terminal",
        c.save(
            BASE / "trace.json",
            dict(
                bindings=bind,
                queries=len(chosen),
                verified=3 * len(chosen),
                timing=timing,
                profile=functions(prof),
                raw=pin,
                peak=peak,
                cost=cost,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
