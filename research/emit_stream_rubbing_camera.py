"""Keep inference on the unmarked book, preserve original addresses and seal both splits."""

from __future__ import annotations
import os
import sys
import time
from pathlib import Path
import cv2
import torch

from radial.stream_rubbing_camera import RubbingCamera, admits
from radial.stream_locator import RegionLayer, order, detect, surface
from research.train_stream_rubbing_camera import FIT, ADMIT, BUNDLE, BASE, CLAY, bindings
from research.stream_rubbings import ROOT, PUBLIC, verify, source, images, sha, write
from research.stream_rubbing_baselines import BENCH, PIN, classical, options
from research.stream_impressions import STUDY, WORK
from research.stream_runtime import job
from research.stream_tablets import pictures
from research.check_stream_folio_gate import pages
from research.stream_exam_kit import save_rows
from research.stream_legend import read

FROZEN = PUBLIC / "freeze.json"
TREATMENTS = ("camera", "contrast", "clay")
DOMAINS = ("heji", "huadong", "control")


def path(part):
    if part not in DOMAINS:
        raise ValueError(part)
    return ROOT / (part + ".answers.jsonl.gz")


def restore(fit, clay, device):
    info = source(PIN)
    stamp = bindings()
    record = verify(FIT, fit)
    if stamp != record["binding"] or verify(ADMIT, record["admission"])["bindings"] != stamp:
        raise ValueError("fit procedure changed")
    if record["training"]["updates"] != 16384 or record["cost"]["swap"]:
        raise ValueError("incomplete fit")
    selected = record["calibration"]["choice"]
    if options(record["calibration"]["variants"]) != selected:
        raise ValueError("different choice")
    camera = RubbingCamera.load(BUNDLE, expected=record["camera"], device=device)
    if (
        list(camera.levels) != selected["levels"]
        or camera.cut != selected["cut"]
        or sha(BUNDLE.parent / "camera.safetensors") != record["training"]["weights"]
    ):
        raise ValueError("configuration")
    clayfit = verify(STUDY / "fit.json", clay)
    control = RegionLayer.load(
        None, WORK / clayfit["chosen"] / "model.json", expected=clayfit["private_release"], device=device
    )
    settings = tuple(verify(BENCH, BASE)["choice"]["settings"])
    return (info, camera, control, settings)


def code():
    return {
        k: sha(k)
        for k in (
            str(Path(__file__)),
            "research/check_stream_folio_gate.py",
            "research/stream_ancient_material.py",
            "radial/stream_folio.py",
            "research/stream_exam_kit.py",
            "research/train_stream_rubbing_camera.py",
            "research/stream_impressions.py",
            "research/stream_plate_sources.py",
        )
    }


def controls():
    for r, im in pages("test"):
        yield dict(kind=r["domain"], key=r["sha"], group=r["group"]), im
    for name, im in pictures("test", CLAY):
        yield dict(kind="tablet", key=name, group="tablet"), im


def portable(im, spots):
    folio = surface(im, spots)
    return dict(
        rects=[dict(box=s.box, score=s.score, line=s.line) for s in spots], original=folio.fingerprint
    )


def part(panel, bundle):
    from collections import Counter

    info, camera, control, settings = bundle
    start = time.perf_counter()
    counts = Counter()

    def calls():
        for i, (sample, im) in enumerate(controls() if panel == "control" else images(info, panel)):
            record = dict(sample=sample, size=im.size)
            counts[sample["kind"] if panel == "control" else panel] += 1
            now = time.perf_counter()
            proposed = camera.locate([im])[0]
            elapsed = time.perf_counter() - now
            record.update(
                camera=portable(im, proposed), admitted=admits(proposed), camera_seconds=elapsed
            )
            if panel != "control":
                now = time.perf_counter()
                baseline = classical(im, [settings])[settings]
                record.update(
                    contrast=portable(im, baseline), contrast_seconds=time.perf_counter() - now
                )
                now = time.perf_counter()
                reference = order(detect(control.model, im), control.threshold)
                record.update(clay=portable(im, reference), clay_seconds=time.perf_counter() - now)
            if (i + 1) % 100 == 0:
                print(panel, i + 1, round(time.perf_counter() - start, 2), flush=True)
            yield record

    digest = save_rows(path(panel), calls())
    if panel == "control":
        if counts["ancient"] != 96 or counts["tablet"] != 30 or sum(counts.values()) != 723:
            raise ValueError(counts)
    elif counts[panel] != info["parts"][panel]["count"]:
        raise ValueError("incomplete roster")
    return dict(ledger=digest, counts=dict(counts), seconds=time.perf_counter() - start)


def emit(fit, clay):
    if FROZEN.exists() or any(path(k).exists() for k in DOMAINS):
        raise FileExistsError("Protected predictions")
    bench = read(BENCH)
    start = time.perf_counter()
    before = code()
    with job(0.53) as run:
        if run.world != 1:
            raise ValueError("single card")
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = True
        bundle = restore(fit, clay, run.device)
        result = {p: part(p, bundle) for p in DOMAINS}
        use = run.usage()
    if before != code() or bench != read(BENCH) or sha(FIT) != fit or sha(STUDY / "fit.json") != clay:
        raise ValueError("source changed")
    limited = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[
        -1
    ].strip("/")
    write(
        FROZEN,
        dict(
            fit=fit,
            clay=clay,
            source=PIN,
            code=before,
            baseline=BASE,
            parts=result,
            gpu=use,
            peak=int((limited / "memory.peak").read_text()),
            swap=int((limited / "memory.swap.peak").read_text()),
            wall=time.perf_counter() - start,
            invocation=os.environ.get("INVOCATION_ID"),
        ),
    )
    print(sha(FROZEN), result, use, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    emit(*sys.argv[1:])
