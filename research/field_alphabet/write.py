"""First choose a book through the ordinary and checked title channels.

Keep both paths, both sets of motor parameters and both kinds of intervention.
No comparison to expected outputs before every free path has been archived.
"""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import os
import torch
import cv2
from equisymbol.visual_dialogue import (
    field_reader,
    field_alphabet as m,
    columns,
    volume,
    library,
    prompt,
    verified,
)
from research.ink_prediction import learner
from research.inline_glyphs import choose, traces
from research.visual_library import ledger
from research.visual_dialogue import common as c, responses, prepare, device
from research.reading_field import study as d
from research.reading_rotation import precision
from . import study as s, replay, packets


def pins(pin):
    rec = s.read("replay", pin)
    assert rec["checks"] == 16 and rec["prefix"]["identical_after_erasure"]
    fits = {k: s.read("fit-" + k, rec["fits"][k]) for k in m.MODES}
    for k, v in fits.items():
        c.check(s.weights(k), v["weights"])
    fs = "verified focus verify_name fovea subject shape_names ink_writer columns".split()
    c.check(verified.RELEASE, verified.DECISION)
    bound = rec["bindings"] | s.bind(
        s.path("replay"),
        s.R / "write.py",
        verified.RELEASE,
        c.BASE / "visual-focus" / "result.json",
        c.R / "device.py",
        *(c.M / (f + ".py") for f in fs),
    )
    return fits, bound


CHANNELS = {
    "ink": ("ink", "checked"),
    "fixed": ("fixed", "checked"),
    "ordinary": ("ink", "ordinary"),
    "given": ("ink", "given"),
    "fixed_given": ("fixed", "given"),
    "shift": ("ink", "given"),
}


def address(table):
    return tuple((r.ink.digest, r.label, r.reading) for r in table.rows)


def run(net, proc, writers, eye, book, row, archive, seen, counts, latency):
    t = device.tick()
    supplied = traces.supplied(book, row)
    latency["supplied_s"] += device.tick() - t
    turns = []
    for q in row["questions"]:
        t = device.tick()
        im = ledger.picture(q)
        ask = prompt.Plane.prepare(proc, im, prompt.ASK)
        title = field_reader.propose(net, proc, ask)
        standard, status = library.read_page(book, title)
        latency["ordinary_title_s"] += device.tick() - t
        t = device.tick()
        check, candidate = field_reader.check(eye, im, title)
        active, verified_status = library.read_page(book, candidate)
        latency["verify_title_s"] += device.tick() - t
        counts["requests"] += 1
        counts["points"] += check.evidence.route == "point"
        pages = dict(checked=active, ordinary=standard, given=supplied)
        cache = {}
        called = {}
        methods = {}
        for arm, (mode, view) in CHANNELS.items():
            page = pages[view]
            if page is None:
                methods[arm] = None
                continue
            sig = address(page)
            if sig not in cache:
                t = device.tick()
                summary = ledger.summary(page)
                bank, state = writers[mode].prepare(net, proc, ask, page)
                latency["prompt_s"] += device.tick() - t
                cache[sig] = (summary, bank, state)
                counts["encoded"] += 1
                counts["printed"] += bank.sources
                counts["available"] += sum(bank.available[m.N : m.END])
            summary, bank, state = cache[sig]
            key = (sig, mode, arm == "shift")
            if key not in called:
                t = device.tick()
                out = writers[mode].write(net, bank, state, shift=arm == "shift")
                latency[arm + "_s"] += device.tick() - t
                counts[arm] += 1
                counts["decisions"] += len(out.records)
                counts["fallback"] += out.fallback
                counts["cap"] += out.status == "cap"
                t = device.tick()
                called[key] = dict(
                    input=summary, answer=packets.archive(archive, seen, bank, out)
                )
                latency["archive_s"] += device.tick() - t
            methods[arm] = called[key]
        turns.append(
            dict(
                question=q["question"],
                status=status,
                verified_status=verified_status,
                title=dict(
                    limit=columns.MAX_TITLE, **responses.archive(archive, seen, title)
                ),
                point=check.record(),
                methods=methods,
            )
        )
        cache.clear()
    return dict(source=traces.identity(row), turns=turns)


def main(pin):
    precision.fixed()
    cv2.setNumThreads(1)
    start = s.begin("write", True)
    fits, bound = pins(pin)
    source = choose.source(s.REQUESTS, "review")
    assert len(source) == 128 and all(len(r["questions"]) == 6 for r in source)
    dest = s.W / "answers"
    dest.mkdir(mode=0o700, exist_ok=True)
    stamp = c.digest(c.orjson.dumps([pin, bound], option=c.orjson.OPT_SORT_KEYS))
    gpu = {}
    log = []
    with volume.library() as book, d.restore("8b", gpu) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        loc = field_reader.locator()
        writers = {k: replay.restore(net, proc, k, fits[k]) for k in m.MODES}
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
                            run(
                                net,
                                proc,
                                writers,
                                loc,
                                book,
                                r,
                                z,
                                seen,
                                counts,
                                latency,
                            )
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
        replay=pin,
        blocks=log,
        counts=totals,
        latency=times,
        gpu=gpu,
        stamp=stamp,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
