"""One fixed generalist control on original scans, with exactly its published processor."""

from __future__ import annotations
import os
import sys
from time import perf_counter

import numpy as np
import torch
from research.printed_questions import prepare as q, emit as raw
from research.stream_foreign_features import resources
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.glyph_law.inputs import bounds
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from . import archives as a, enroll as e

REQUESTS = a.PUBLIC / "requests.json"
INPUT = a.PRIVATE / "requests.jsonl.gz"
OUT = a.PUBLIC / "large.json"
OUTPUT = a.PRIVATE / "large.jsonl.gz"
FILES = ("research/document_reading/larger.py", *q.CODE, *raw.CODE)
VIEWS = ("image", "question")
PREVIOUS = "f6cefe410fc194a03b92dd8b04b00f330e8f7361cc024c6a860627d6d84213ba"


def identity(pin):
    if not __debug__ or not pin or sha(q.OUT) != PREVIOUS or sha(e.PUBLIC) != pin:
        raise ValueError("Require external input pin and fixed generator release")
    info = read(q.OUT)
    if info["bindings"] != q.binding(q.RULE):
        raise ValueError("Changed official generation settings")
    return dict(
        originals=pin,
        previous=PREVIOUS,
        code={k: sha(k) for k in FILES},
        selection=e.RULE,
        model=info["bindings"]["files"]["model.safetensors"],
        revision=info["bindings"]["revision"],
        cap=q.LIMIT,
        views=list(VIEWS),
    )


def package(r):
    return dict(id=r["id"], key="en-scan", questions=[r["question"]])


def signed(pin):
    if not pin or sha(REQUESTS) != pin:
        raise ValueError("Unknown prompts")
    h = read(REQUESTS)
    b = h["binding"]
    if b != identity(b["originals"]) or not h["complete"]:
        raise ValueError("Incomplete generator plan")
    items = list(load_rows(INPUT, h["sha256"]))
    pairs = e.selected(e.verify(b["originals"]))
    for t, (m, (view, r)) in enumerate(zip(items, ((v, u) for v in VIEWS for u in pairs), strict=True)):
        if (
            m["id"] != r["id"]
            or m["slot"] != 0
            or m["view"] != view
            or m["clock"] != (view == "image")
            or m["question"] != e.tag(r["question"])
            or m["raster"] != (r["encoded"] if view == "image" else None)
            or m["index"] != r["index"]
            or m["timing"] != t % e.PANELS
        ):
            raise ValueError("Unexpected request")
    return h, items


def plan(pin):
    os.umask(0o077)
    start = perf_counter()
    root = bounds(10, False)
    if REQUESTS.exists() or INPUT.exists():
        raise FileExistsError("Keep the first prompts")
    b = identity(pin)
    source, blobs = e.originals(pin)
    rows = e.selected(source)
    proc = q.processor()
    requests = []
    stats = {}
    for v in VIEWS:
        by_view = []
        for r in rows:
            png = blobs[r["page"]] if v == "image" else None
            item = q.measure(proc, package(r), 0, v, png, True)
            item.update(index=r["index"], timing=r["timing"])
            requests.append(item)
            by_view.append(item)
        stats[v] = dict(
            calls=len(by_view),
            largest=max(x["pieces"] for x in by_view),
            pieces=sum(x["pieces"] for x in by_view),
            visual=sum(x["visual"] for x in by_view),
        )
    checksum = save_rows(INPUT, requests)
    assert list(load_rows(INPUT, checksum)) == requests
    write(
        REQUESTS,
        dict(binding=b, summary=stats, sha256=checksum, cost=e.cost(root, start), complete=True),
    )
    assert signed(sha(REQUESTS))[1] == requests
    print("terminal", sha(REQUESTS), stats, flush=True)


def durations(rows):
    if len(rows) != e.PANELS or [r["timing"] for r in rows] != list(range(len(rows))):
        raise ValueError("Incomplete timed set or replacement")
    times = np.asarray([r["ns"] for r in rows], dtype=np.int64)
    if not (times > 0).all():
        raise ValueError("Missing duration")
    return dict(
        first_ms=int(times[0]) / 1e6,
        total_seconds=int(times.sum()) / 1e9,
        median_ms=float(np.median(times)) / 1e6,
        p95_ms=float(np.quantile(times, 0.95)) / 1e6,
    )


def summary(rows):
    return {
        v: dict(
            calls=len(z),
            generated=sum(len(r["ids"]) for r in z),
            limit=sum(r["stop"] == "limit" for r in z),
            **durations(z),
        )
        for v in VIEWS
        if (z := [r for r in rows if r["view"] == v])
    }


def guard(start):
    r = resources(start)
    if (
        r["wall_seconds"] > 5400
        or r["allocated"] > 21 << 30
        or r["cgroup_peak"] > 20 << 30
        or r["swap"]
        or "4090" not in r["name"]
    ):
        raise RuntimeError("Scan resource limit", r)
    return r


def verify(pin, requests):
    if not pin or sha(OUT) != pin:
        raise ValueError("Unverified baseline")
    b = read(OUT)
    h, items = signed(requests)
    rows = list(load_rows(OUTPUT, b["answers"]))
    proc = q.processor()
    if (
        b["requests"] != requests
        or b["binding"] != h["binding"]
        or not b["complete"]
        or b["parameters"]["sha256"] != h["binding"]["model"]
        or b["summary"] != summary(rows)
    ):
        raise ValueError("Release changed")
    for m, r in zip(items, rows, strict=True):
        answer = raw.decode(proc, r["ids"], b["parameters"]["stops"])
        if r != {**m, **answer, "ns": r["ns"]}:
            raise ValueError("Raw text, pieces or addresses changed")
    return rows


@torch.inference_mode()
def emit(pin):
    os.umask(0o077)
    start = perf_counter()
    bounds(20, True)
    if OUT.exists() or OUTPUT.exists():
        raise FileExistsError("Preserve original control")
    h, items = signed(pin)
    rows, blobs = e.originals(h["binding"]["originals"])
    if q.release.verified()["model.safetensors"]["sha256"] != h["binding"]["model"]:
        raise ValueError("Not the frozen publisher release")
    with job(0.84) as run:
        if run.world != 1:
            raise ValueError("One GPU")
        power = [energy(run.gpus)]
        t = perf_counter()
        proc = q.processor()
        model, params = raw.restore(proc, run.device)
        torch.cuda.synchronize()
        duration = perf_counter() - t
        z = []
        for j, m in enumerate(items, 1):
            r = rows[m["index"]]
            png = blobs[r["page"]] if m["view"] == "image" else None
            result, ns = raw.measure(model, proc, run.device, params["stops"], m, package(r), png, True)
            z.append(dict(**m, **result, ns=ns))
            if j % e.PANELS == 0:
                power.append(energy(run.gpus))
            if j % 32 == 0:
                print("scan", j, round(perf_counter() - start, 2), guard(start)["allocated"], flush=True)
        if not len(z) == 2 * e.PANELS or len(power) != 3:
            raise ValueError("Missing control")
        stamp = save_rows(OUTPUT, z)
        assert list(load_rows(OUTPUT, stamp)) == z
        report = dict(
            binding=h["binding"],
            requests=pin,
            parameters=params,
            load=duration,
            summary=summary(z),
            answers=stamp,
            cost=guard(start),
            energy=power,
            complete=True,
        )
        write(OUT, report)
        print("terminal", sha(OUT), report["summary"], flush=True)


if __name__ == "__main__":
    {"plan": plan, "emit": emit}[sys.argv[1]](*sys.argv[2:])
