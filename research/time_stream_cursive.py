"""Complete picture requests at batch one on the original 34-case replay."""

from __future__ import annotations
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from time import perf_counter_ns, perf_counter
from statistics import median
import os
import platform
import sys
import json

import cv2
import torch
from radial.stream_visible_reply import DRAW, LIFT
from research import measure_stream_signed_ink as signs
from research import replay_stream_written_state as prior, compare_stream_replies as grades
from research import emit_stream_cursive as raw
from research import train_stream_votes as meter
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha, read
from research.stream_exam_kit import load_rows, save_rows

PANEL = "abb70f3d76b913998fe6c069c6be9c61bdba7d2248ffbbf9fd0a715f814fe7ea"
PARENT = "d375cfbe79af1487741b751b96b61147aadc6c806d31cf3042878e67905d270e"
ARMS = ("large", "tied", "separate")
PUBLIC = raw.pen.DOC
PRIVATE = raw.pen.LOCAL
CODE = (
    *prior.CODE,
    *raw.BIND,
    "research/time_stream_cursive.py",
    "research/measure_stream_signed_ink.py",
)


def cohort(score, tied, separate):
    if (
        not __debug__
        or sha(grades.result("reciprocal")) != score
        or sha(prior.RESULT) != PANEL
        or sha(prior.PUBLIC / "protocol.md") != prior.POLICY
    ):
        raise ValueError("Not the matched suite")
    spec, original = prior.released.live(PARENT, verify_weights=True)
    assert spec["fit"] == raw.LARGE
    pins = {"large": raw.LARGE}
    selected = list(prior.registered(original))
    assert len(selected) == 34 and all(q.page for _, q, _ in selected)
    keep = {(suite, q.uid): {"large": answer} for suite, q, answer in selected}
    for arm, pin in zip(ARMS[1:], (tied, separate), strict=True):
        path = signs.target(arm)
        if sha(path) != pin:
            raise ValueError("Optical record mismatch")
        report = read(path)
        bind, roster = raw.live(arm, report["freeze"], verify_weights=True)
        assert report["arm"] == arm and bind["parent"] == PARENT and bind["fit"] == report["fit"]
        pins[arm] = report["fit"]
        for suite, names in prior.identities().items():
            pending = set(names)
            questions = {q.uid: q for s, q, _ in selected if s == suite}
            for r in raw.saved(arm, suite, roster):
                if r["uid"] in pending:
                    keep[(suite, r["uid"])][arm] = prior.reader.recover(questions[r["uid"]], r["call"])
                    pending.remove(r["uid"])
                if not pending:
                    break
            assert not pending
    return pins, [(q, keep[suite, q.uid]) for suite, q, _ in selected], spec["interpreter"]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter_ns()


def restore(arm, pin, guide, device):
    t = sync(device)
    if arm == "large":
        actor = prior.ink.Writer.load(pin, device=device)
        readback = prior.ink.visual.Interpreter.load(guide, device=device)
        paths = [
            prior.ink.release(pin)[0],
            prior.ink.ROOT / prior.capture.CAMERA,
            prior.ink.visual.receipt(guide)[0],
        ]
        parts = [actor.model, actor.camera, readback.net]
    else:
        actor = raw.pen.Writer.load(arm, pin, device=device)
        readback = actor
        paths = [raw.pen.release(arm, pin)[0]]
        parts = [actor.model]
    elapsed = sync(device) - t
    counts = [sum(v.numel() for v in m.parameters()) for m in parts]
    return (actor, readback), dict(
        restore_ns=elapsed,
        parameters=counts,
        total=sum(counts),
        files=[dict(sha256=sha(f), bytes=f.stat().st_size) for f in paths],
        archive_bytes=sum(f.stat().st_size for f in paths),
        tensor_bytes=sum(v.numel() * v.element_size() for m in parts for v in m.parameters()),
    )


def inventory(answer, reading):
    cells = answer.cells
    glyphs = sum(e.verb == DRAW for e in answer.decisions.events)
    copied = sum(e.size for e in answer.decisions.events if e.verb == LIFT)
    assert glyphs + copied == len(cells) == len(reading.names)
    page = prior.picture.sheet(cells) if len(cells) else b""
    return dict(
        actions=len(answer.decisions.events),
        painted=glyphs,
        original=copied,
        cells=len(cells),
        stop=answer.stop,
        rgba=sum(len(c.rgba) for c in cells.cells),
        serialized=len(page),
        fingerprint=cells.fingerprint,
        portable=sha256(page).hexdigest(),
        spelling=sha256(json.dumps(reading.names, ensure_ascii=False).encode()).hexdigest(),
    )


def execute(q, engine, device, check):
    main, readback = engine
    started = sync(device)
    full = main.write(q.page, maximum=q.limit)
    issued = sync(device)
    names = prior.ink.interpret(full, readback)
    finished = sync(device)
    single = main.write(q.page, maximum=1)
    end = sync(device)
    # The one-action call includes observing the complete original page every time.
    assert len(single.decisions.events) == 1
    a, b = map(lambda x: x.decisions.events[0], (single, full))
    payload = inventory(full, names)
    return dict(
        **payload,
        limit=int(q.limit),
        length=len(q.page.positions),
        input=prior.wire.original(q.page),
        ink_ns=issued - started,
        read_ns=finished - issued,
        total_ns=finished - started,
        step_ns=end - finished,
        first_event=prior.signature(a) == prior.signature(b),
        first_ink=a.ink == b.ink,
        compare=prior.compare(full, check),
    )


def rounds(n=6):
    for t in range(n):
        yield [(t + i) % 3 for i in range(3)]


def group(log):
    tables = {}
    for arm in ARMS:
        block = [[r for r in log if r["sweep"] == j and r["arm"] == arm] for j in range(6)]
        baseline = block[0]
        assert len(baseline) == 34
        for rows in block:
            for p, q in zip(baseline, rows, strict=True):
                assert (p["input"], p["limit"], p["index"]) == (q["input"], q["limit"], q["index"])

        def total(rows, key):
            return sum(v[key] for v in rows)

        def timing(key):
            x = [total(rows, key) / 1e6 for rows in block[1:]]
            return dict(panel_ms=x, median_ms=median(x), ms_per_case=median(x) / len(baseline))

        tables[arm] = dict(
            timing={k: timing(k + "_ns") for k in ("ink", "read", "total", "step")},
            identical_repeats=sum(
                all(
                    (a["portable"], a["spelling"], a["stop"])
                    == (b["portable"], b["spelling"], b["stop"])
                    for a, b in zip(baseline, seq, strict=True)
                )
                for seq in block[1:]
            ),
            first_action=total(baseline, "first_event"),
            first_ink=total(baseline, "first_ink"),
            stops=Counter(r["stop"] for r in baseline),
            prior={
                k: sum(int(r["compare"][k]) for r in baseline) for k in ("engine", "identical", "exact")
            },
            inputs=total(baseline, "length"),
            outputs={
                k: total(baseline, k)
                for k in ("actions", "original", "painted", "cells", "rgba", "serialized")
            },
        )
    for arm, group in tables.items():
        group["times_large"] = {
            tag: tables["large"]["timing"][tag]["median_ms"] / v["median_ms"]
            for tag, v in group["timing"].items()
        }
    return tables


def run(hardware, models, rows, device):
    ledger = []
    for i, rotation in enumerate(rounds()):
        for j in rotation:
            arm = ARMS[j]
            start = perf_counter()
            for index, (q, frozen) in enumerate(rows):
                x = execute(q, models[arm], device, frozen[arm])
                ledger.append(dict(arm=arm, index=index, sweep=i, **x))
            print(hardware, i, arm, round(perf_counter() - start, 3), flush=True)
    return ledger


@torch.inference_mode()
def main(hardware, score, tied, separate):
    start = perf_counter()
    if hardware not in ("cpu", "cuda") or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Choose one host core and optionally GPU 0")
    target = PUBLIC / (hardware + ".json")
    data = PRIVATE / (hardware + ".jsonl.gz")
    if data.exists() or target.exists():
        raise FileExistsError(data)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if hardware == "cpu":
        cgroup = cpu()
    pins, rows, guide = cohort(score, tied, separate)
    with raw.job(0.64) if hardware == "cuda" else nullcontext() as owner:
        assert owner is None or owner.gpus == (0,)
        device = owner.device if owner else torch.device("cpu")
        before = raw.energy(owner.gpus) if owner else None
        loaded = {}
        models = {}
        for arm, pin in pins.items():
            models[arm], loaded[arm] = restore(arm, pin, guide, device)
        log = run(hardware, models, rows, device)
        after = raw.energy(owner.gpus) if owner else None
        stats = group(log)
        assert len(log) == 612 and list(load_rows(data, save_rows(data, log))) == log
        assert sha(grades.result("reciprocal")) == score and sha(prior.RESULT) == PANEL
        cost = meter.guard(start, 5400) if owner else receipt(cgroup, start)
        assert perf_counter() - start < 5400
        write(
            target,
            dict(
                bindings=dict(
                    ledger=sha(data),
                    parent=PARENT,
                    selection=PANEL,
                    release=pins,
                    signs=[tied, separate],
                    score=score,
                    code={k: sha(k) for k in CODE},
                ),
                cost=cost,
                cpu=next(iter(os.sched_getaffinity(0))),
                platform=platform.platform(),
                precision="float32",
                torch=str(torch.__version__),
                hardware=hardware,
                cases=len(rows),
                warmup=1,
                measured=5,
                energy_mJ=[before, after],
                timing=stats,
                restore=loaded,
            ),
        )
        print(sha(target), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
