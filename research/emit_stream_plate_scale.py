"""Photographs in, rectangles out. No comparison with evaluation positions."""

from collections import Counter
from pathlib import Path
import os
import sys
import time

import cv2
from radial.stream_plate_scale import ScaleCamera
from radial.stream_rubbing_camera import admits
from research.choose_stream_plate_scale import OUT, TEMP, setup, config, job, verify, sha, write
from research.grade_stream_rubbing_camera import released, images
from research.emit_stream_rubbing_camera import portable
from research.stream_exam_kit import save_rows, load_rows

PANELS = ("heji", "huadong")
FROZEN = OUT / "freeze.json"
FIRST = "a9aec9a7553817d741b5baf1fc9edb4c303b2080f479f1bdbe66423f8761ae01"


def ledger(part):
    if part not in PANELS:
        raise ValueError("Unknown collection")
    return TEMP / (part + ".jsonl.gz")


def closure():
    return {
        p: sha(p)
        for p in (
            "research/emit_stream_plate_scale.py",
            "research/emit_stream_rubbing_camera.py",
            "research/grade_stream_rubbing_camera.py",
            "research/stream_exam_kit.py",
        )
    }


def collect(layer, info, part, prior):
    start = time.perf_counter()
    sums = Counter()

    def outputs():
        for i, ((row, im), old) in enumerate(zip(images(info, part), prior, strict=True)):
            t = time.perf_counter()
            predictions, detailed = layer.propose(im)
            secs = time.perf_counter() - t
            got = portable(im, predictions)
            if row != old["sample"] or (not detailed and got["original"] != old["camera"]["original"]):
                raise ValueError("changed input or non-triggered output")
            sums["pieces"] += 1
            sums["proposals"] += len(predictions)
            sums["detailed"] += int(detailed)
            yield dict(
                sample=row,
                size=im.size,
                camera=got,
                admitted=admits(predictions),
                detail=detailed,
                seconds=secs,
            )
            if (i + 1) % 100 == 0:
                print(part, i + 1, dict(sums), round(time.perf_counter() - start, 2))

    handle = save_rows(ledger(part), outputs())
    return dict(ledger=handle, counts=sums, seconds=time.perf_counter() - start)


def main(selected):
    start = time.perf_counter()
    cv2.setNumThreads(1)
    if FROZEN.exists():
        raise FileExistsError("Already emitted")
    policy = config(selected)
    info, prior = released(FIRST)
    with job(0.40) as owner:
        layer = ScaleCamera(setup(owner.device), policy)
        rows = {k: collect(layer, info, k, prior[k]) for k in PANELS}
        gpu = owner.usage()
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    write(
        FROZEN,
        dict(
            implementation=closure(),
            first=FIRST,
            selected=selected,
            parts=rows,
            wall=time.perf_counter() - start,
            invocation=os.environ.get("INVOCATION_ID"),
            peak=int((group / "memory.peak").read_text()),
            swap=int((group / "memory.swap.peak").read_text()),
            gpu=gpu,
        ),
    )
    print(sha(FROZEN), rows, gpu)


def restore(pin):
    freeze = verify(FROZEN, pin)
    if freeze["first"] != FIRST or freeze["implementation"] != closure() or freeze["swap"]:
        raise ValueError("changed camera")
    config(freeze["selected"])
    info, prior = released(FIRST)
    results = {}
    for k in PANELS:
        items = list(load_rows(ledger(k), freeze["parts"][k]["ledger"]))
        if [r["sample"] for r in items] != [r["sample"] for r in prior[k]]:
            raise ValueError("page order changed")
        results[k] = items
    return info, results, prior


if __name__ == "__main__":
    main(*sys.argv[1:])
