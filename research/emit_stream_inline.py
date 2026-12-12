"""Calibrate on the 30 primary development pages. Capture test pixels without targets."""

from __future__ import annotations
from dataclasses import asdict
from fractions import Fraction
from itertools import groupby
import gzip
import os
from pathlib import Path
import time
import sys
import cv2
import numpy as np
import orjson
import torch

from radial.stream_inline import Paragraph, Mark, iou, adjust
from radial.stream_paragraph import original_bounds, combine
from radial.stream_unified import Model
from radial.stream_exchange import loads, dumps
from research.stream_inline_material import source_data, inputs, LOCAL, PUBLIC, digest
from research.stream_legend import EVIDENCE, read, sha, write

SOURCE = "4fe83e786bd6f2b3af5aca92a7b88f5271072f5ebd46d01b759628f86b93a0c9"
CARD = EVIDENCE / "desk/model.json"
BASE = "91abe75244f636ac4a00fb33b2d82d43582efc7c8e2e7c288cec99d8adbf7ddc"
OPTICS = "fbb2e9f7d7414d94ca16c5a7ec75b3169d54a50eb67dba64419718ef85ef0341"
ARM = ("paragraph", "camera", "trimmed")
MODULES = (
    "stream_inline",
    "stream_paragraph",
    "stream_capture",
    "stream_unified",
    "stream_folio",
    "stream_exchange",
    "stream_tape",
    "stream_open_model",
    "stream_vision",
)
FLOOR = 0.001


def controls(image, seen):
    out = []
    for c, b in zip(seen.folio.cells, original_bounds(seen, image), strict=True):
        if b is None:
            continue
        p = 1.0 if c.method in ("sign", "region") or c.confidence is None else 1.0 - float(c.confidence)
        out.append(Mark(b, p))
    return out


def optimize(truth, proposals, empty_ok):
    """Prefixes of a global confidence order. Update a maximum matching online."""
    if len(truth) != len(proposals):
        raise ValueError("unequal calibration rows")
    positive = sum(map(len, truth))
    assert positive
    edges = {}
    ranked = []
    for i, (gold, candidates) in enumerate(zip(truth, proposals, strict=True)):
        for j, m in enumerate(candidates):
            edges[i, j] = [(i, t) for t, b in enumerate(gold) if b and iou(m.box, b) >= 0.5]
            ranked.append((m.probability, (i, j)))
    matched = {}

    def path(q, visited):
        for t in edges[q]:
            if t in visited:
                continue
            visited.add(t)
            if t not in matched or path(matched[t], visited):
                matched[t] = q
                return True
        return False

    examined = 0

    def snapshot(threshold):
        tp = len(matched)
        fp = examined - tp
        f = Fraction(2 * tp, examined + positive)
        return (f, -fp, threshold), dict(
            f1=float(f), tp=tp, fp=fp, fn=positive - tp, threshold=threshold
        )

    if empty_ok or not ranked or max(ranked)[0] < 1:
        best = snapshot(1.0)
    else:
        best = None
    for t, s in groupby(sorted(ranked, reverse=True), lambda row: row[0]):
        for _, q in s:
            examined += 1
            path(q, set())
        item = snapshot(t)
        if best is None or item[0] > best[0]:
            best = item
    return best[1]


def private_rows(name, values):
    file = LOCAL / (name + ".jsonl.gz")
    with file.open("wb") as out, gzip.GzipFile(fileobj=out, filename="", mtime=0, mode="wb") as fp:
        for r in values:
            fp.write(orjson.dumps(r, option=orjson.OPT_APPEND_NEWLINE))
    return file.name, sha(file)


def raw_read(agent, picker, image, calibration):
    t = time.perf_counter()
    seen = agent.camera(image)
    seen.verify()
    c = controls(image, seen)
    v = time.perf_counter()
    proposals = picker.candidates(image, floor=FLOOR if calibration else picker.threshold)
    stop = time.perf_counter()
    foreground = np.asarray(image.convert("L")) < 180
    refined = [Mark(box, m.probability) for m in c if (box := adjust(m.box, foreground)) is not None]
    return (
        seen,
        dict(paragraph=proposals, camera=c, trimmed=refined),
        dict(camera=v - t, centres=stop - v, refine=time.perf_counter() - stop),
    )


def calibration(agent, picker):
    meta = source_data(SOURCE)
    p = LOCAL / "calibration.json"
    if sha(p) != meta["files"][p.name]:
        raise ValueError("development references")
    dev = read(p)
    rows = []
    truth = []
    proposals = {k: [] for k in ARM}
    for (r, image), g in zip(inputs(SOURCE, "calibration"), dev, strict=True):
        assert (
            r["source"] == g["source"]
            and r["id"] == g["id"]
            and g["view"] == "flow"
            and g["split"] == "dev"
        )
        _, arms, costs = raw_read(agent, picker, image, True)
        rows.append(dict(**r, arms={k: list(map(asdict, a)) for k, a in arms.items()}, times=costs))
        truth.append(g["gold"])
        for key in ARM:
            proposals[key].append(arms[key])
    if len(rows) != 30:
        raise ValueError("calibration scope")
    return rows, {k: optimize(truth, a, k == "paragraph") for k, a in proposals.items()}


def emission(agent, picker, r, image, thresholds):
    seen, arms, times = raw_read(agent, picker, image, False)
    t = time.perf_counter()
    art = arms["paragraph"]
    chosen = [m for m in arms["camera"] if m.probability >= thresholds["camera"]["threshold"]]
    refined = [m for m in arms["trimmed"] if m.probability >= thresholds["trimmed"]["threshold"]]
    run = combine(image, seen, art, agent.joint.alphabet.spelling)
    receipt = agent.joint.encode(run.surface)
    serialized = dumps(receipt)
    tape = loads(serialized, agent.joint)
    readback = agent.joint.read(tape)
    if readback.cells.fingerprint != run.surface.fingerprint:
        raise ValueError("raw carrier mismatch")
    marks = [
        dict(box=g.box, probability=g.confidence, position=pos, rgba=g.digest)
        for g, pos in zip(run.illustrations.cells, run.positions, strict=True)
    ]
    assert len(marks) == len(art)
    for m in marks:
        if readback.cells.cells[m["position"]].digest != m["rgba"]:
            raise ValueError("lost inline object")
    times["join_and_check"] = time.perf_counter() - t
    obj = {i for i, _ in readback.objects}
    return dict(
        **r,
        width=image.width,
        height=image.height,
        arms=dict(
            paragraph=marks,
            camera=list(map(asdict, chosen)),
            pool=list(map(asdict, arms["camera"])),
            trimmed=list(map(asdict, refined)),
            tight_pool=list(map(asdict, arms["trimmed"])),
        ),
        detail=dict(
            kind=seen.kind,
            turns=int(seen.view.orientation.turns),
            deskew=float(seen.view.deskew),
            length=len(seen.folio),
            final_length=len(run.surface),
            dynamic_markers=len(obj.intersection(run.positions)),
            dynamic=len(obj),
            actions=len(readback.addresses),
            distinct=len(tape.bank),
            compressed=len(serialized),
            content=run.surface.fingerprint,
            carrier=digest(serialized),
        ),
        times=times,
    )


def model(fit):
    source_data(SOURCE)
    path = PUBLIC / "fit.json"
    if sha(path) != fit or sha(EVIDENCE / "optical-lock.json") != OPTICS or sha(CARD) != BASE:
        raise ValueError("wrong detector or camera")
    info = read(path)
    if (
        info["pins"]["inline/sources.json"] != SOURCE
        or info["action"] != "fit"
        or info["updates"] != 6144
    ):
        raise ValueError("incomplete fitting")
    if info["bindings"]["radial/stream_inline.py"] != sha("radial/stream_inline.py"):
        raise ValueError("detector changed")
    detector = Paragraph.load(
        LOCAL / "inline.safetensors", expected=info["file"]["weights"], threshold=1.0
    )
    agent, _ = Model.load(CARD, expected=BASE, books=False, with_shelf=False)
    return detector, agent


def cpu():
    cv2.setNumThreads(1)
    assert torch.get_num_threads() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    root = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    quota, period = map(int, (root / "cpu.max").read_text().split())
    if (
        (root / "memory.swap.max").read_text().strip() != "0"
        or int((root / "memory.max").read_text()) > 5 * 2**30
        or quota > period
    ):
        raise ValueError("review bounds")
    return root


def receipt(root, start):
    return dict(
        peak_bytes=int((root / "memory.peak").read_text()),
        swap_bytes=int((root / "memory.swap.peak").read_text()),
        seconds=time.perf_counter() - start,
        cpu_seconds=time.process_time(),
        cpu=1,
    )


def main(fit):
    start = time.perf_counter()
    cg = cpu()
    out = PUBLIC / "freeze.json"
    if out.exists():
        raise FileExistsError("predictions already fixed")
    binding = {
        p: sha(p)
        for p in ["research/emit_stream_inline.py", "evidence/stream-v1/inline/sensitivity.md"]
        + ["radial/" + m + ".py" for m in MODULES]
    }
    detector, agent = model(fit)
    closure = {}
    try:
        dev, values = calibration(agent, detector)
        file, pin = private_rows("proposals", dev)
        closure[file] = pin
        detector.threshold = values["paragraph"]["threshold"]
        cal = dict(
            source=SOURCE,
            fit=fit,
            optics=OPTICS,
            model=BASE,
            proposals=pin,
            selected=values,
            bindings=binding,
        )
        p = PUBLIC / "selection.json"
        write(p, cal)
        selection = sha(p)
        print(selection, values, flush=True)
        emitted = []
        for case, image in inputs(SOURCE, "evaluation"):
            record = emission(agent, detector, case, image, values)
            emitted.append(record)
            if len(emitted) % 50 == 0:
                print(len(emitted), round(time.perf_counter() - start, 2), flush=True)
        if len(emitted) != source_data(SOURCE)["counts"]["evaluation"]:
            raise ValueError("missing output")
        file, pin = private_rows("outputs", emitted)
        closure[file] = pin
        if selection != sha(p) or not all(sha(k) == v for k, v in binding.items()):
            raise ValueError("in-flight edits")
        write(
            out,
            dict(
                **cal,
                selection=selection,
                files=closure,
                rows=len(emitted),
                modes=["paragraph", "camera", "pool", "trimmed", "tight_pool"],
                resource=receipt(cg, start),
                times={
                    k: dict(
                        total=sum(r["times"][k] for r in emitted),
                        median=float(np.median([r["times"][k] for r in emitted])),
                    )
                    for k in emitted[0]["times"]
                },
            ),
        )
        print("terminal", sha(out), flush=True)
    finally:
        agent.close()


if __name__ == "__main__":
    main(sys.argv[1])
