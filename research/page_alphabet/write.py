"""One measured 8B model. Decode the page title once and reuse it exactly."""

from collections import Counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import os
from pathlib import Path
import torch
from equisymbol.visual_dialogue import (
    page_alphabet as p,
    columns,
    volume,
    library,
    ink_writer,
)
from research.inline_glyphs import choose, rollout, traces
from research.visual_library import ledger
from research.visual_dialogue import common as c, responses, device
from research.reading_field import study as d
from research.reading_rotation import precision
from . import study as s, replay


def pins(index, page):
    records = {
        k: s.read("replay-" + k, pin)
        for k, pin in zip(p.MODES, (index, page), strict=True)
    }
    fits = {}
    for k, record in records.items():
        assert (
            record["mode"] == k
            and len(record["checks"]) == 8
            and record["teacher"]["code"]["exact"]
        )
        spec = s.read("fit-" + k, record["fit"])
        c.check(s.weights(k), spec["weights"])
        fits[k] = spec
    for key in ("order", "trial", "trainable", "prefix", "counts"):
        assert fits["index"][key] == fits["page"][key]
    bound = (
        records["page"]["bindings"]
        | records["index"]["bindings"]
        | s.bind(
            s.path("replay-index"),
            s.path("replay-page"),
            s.R / "write.py",
            c.M / "ink_writer.py",
            c.M / "columns.py",
            choose.R / "rollout.py",
            c.R / "device.py",
        )
    )
    return fits, bound


def run(net, proc, writers, book, row, archive, seen, counts, latency):
    t = device.tick()
    asks = rollout.pictures(proc, row)
    supplied = traces.supplied(book, row)
    expected = ledger.summary(supplied)
    picture = library.photograph(proc, supplied)
    latency["prepare_s"] += device.tick() - t
    turns = []
    for q, ask in zip(row["questions"], asks, strict=True):
        stamp = device.tick()
        (title,) = ink_writer.write(
            net, [columns.query(proc, ask)], limit=columns.MAX_TITLE
        )
        page, status = library.read_page(book, title)
        available = ledger.summary(page) if page else None
        same = available == expected
        photo = (
            None if not page else picture if same else library.photograph(proc, page)
        )
        latency["read_s"] += device.tick() - stamp
        counts["requests"] += 1
        counts["shared"] += same
        counts["opened"] += page is not None

        def emit(mode, arm, given, plane, geometry):
            t0 = device.tick()
            (out,), flags = p.generate(
                net, proc, writers[mode], [(ask, plane, given)], shift=arm == "shift"
            )
            latency[arm + "_s"] += device.tick() - t0
            counts[arm] += 1
            counts["fallback"] += flags[0]
            counts["decisions"] += len(out.path)
            return dict(
                input=geometry,
                answer=traces.archive(archive, seen, out),
                fallback=flags[0],
            )

        methods = {}
        for key in p.MODES:
            actual = (
                None
                if page is None
                else emit(key, key + "_actual", page, photo, available)
            )
            extra = (
                actual
                if same
                else emit(key, key + "_extra", supplied, picture, expected)
            )
            methods[key] = dict(actual=actual, supplied=extra)
        methods["shift"] = dict(
            supplied=emit("page", "shift", supplied, picture, expected)
        )
        turns.append(
            dict(
                question=q["question"],
                status=status,
                shared=same,
                title=dict(
                    limit=columns.MAX_TITLE, **responses.archive(archive, seen, title)
                ),
                methods=methods,
            )
        )
    return dict(source=traces.identity(row), turns=turns)


def main(index, page):
    precision.fixed()
    start = s.begin("write", True)
    fits, bound = pins(index, page)
    source = choose.source(s.REQUESTS, "review")
    assert len(source) == 128 and all(len(r["questions"]) == 6 for r in source)
    dest = s.W / "answers"
    dest.mkdir(mode=0o700, exist_ok=True)
    stamp = c.digest(
        c.orjson.dumps([index, page, bound], option=c.orjson.OPT_SORT_KEYS)
    )
    gpu = {}
    log = []
    with volume.library() as book, d.restore("8b", gpu) as (net, proc):
        writers = {k: replay.restore(net, k, fits[k]) for k in p.MODES}
        then = device.tick()
        for j in range(0, 128, 8):
            target = dest / f"{j:03d}"
            cases = source[j : j + 8]
            if not target.exists():
                with TemporaryDirectory(dir=dest) as tmp:
                    stage = Path(tmp) / "publish"
                    stage.mkdir()
                    seen = set()
                    counts = Counter()
                    latency = Counter()
                    with ZipFile(stage / "ink.zip", "x") as z:
                        outputs = [
                            run(net, proc, writers, book, r, z, seen, counts, latency)
                            for r in cases
                        ]
                    rows = c.rows(stage / "sequences.jsonl.gz", outputs)
                    spec = dict(
                        offset=j,
                        stamp=stamp,
                        rows=rows,
                        archive=c.sha(stage / "ink.zip"),
                        calls=counts,
                        latency=latency,
                        packets=len(seen),
                        invocation=os.environ["INVOCATION_ID"],
                    )
                    c.save(stage / "block.json", spec)
                    stage.rename(target)
            rec = c.read(target / "block.json")
            assert (
                rec["offset"] == j
                and rec["stamp"] == stamp
                and rec["calls"]["requests"] == 48
            )
            c.check(target / "sequences.jsonl.gz", rec["rows"])
            c.check(target / "ink.zip", rec["archive"])
            log.append(rec)
            print(
                "written",
                j + 8,
                round(device.tick() - then, 3),
                torch.cuda.max_memory_allocated() >> 20,
                flush=True,
            )
    totals = Counter()
    times = Counter()
    for b in log:
        totals.update(b["calls"])
        times.update(b["latency"])
    assert totals["requests"] == totals["shift"] == 768
    s.publish(
        "write",
        start,
        bound,
        requests=s.REQUESTS,
        index=index,
        page=page,
        blocks=log,
        counts=totals,
        latency=times,
        gpu=gpu,
        stamp=stamp,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
