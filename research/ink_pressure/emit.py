"""Read each pair through the same local application engine. Keep the actual packets."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import cv2
import torch
from safetensors.torch import load

from equisymbol import observed_failures, stream_camera as sc
from research.local_glance import emit as old, study as ref
from research.writing_hands import study as hand
from . import reserve as data, study as s
from .study import c

LOG = "answers.gz"
ZIP = "glyphs.zip"
EARLIER = {k: v for k, v in old.GROUPS.items() if k != "displaced"}
TRIALS = ("intact", "other")
READS = dict(zip(s.SESSIONS, ("control", "varied", "joint"), strict=True))


def bindings():
    return [
        *old.dependencies(),
        *data.files(),
        s.R / "emit.py",
        s.A / "recording.json",
        "equisymbol/observed_failures.py",
        "tests/test_observed_failures.py",
        s.R / "train.py",
        s.R / "preflight.py",
        "equisymbol/local_glance.py",
        "equisymbol/handwriting_page.py",
        "equisymbol/stream_camera.py",
        "equisymbol/paired_capture.py",
        "research/local_glance/study.py",
        c.check(hand.path("hands"), s.STOCK),
        c.check(ref.path("fit"), s.GLASS),
        c.check(ref.path("read"), s.ARCHIVE),
        c.check(ref.path("check"), s.RECOUNT),
        s.A / "positions.md",
    ]


def selection(prediction):
    pred = s.read("predict", prediction)
    earlier = s.read("pressure", pred["earlier"])
    assert all(
        pred[key] == earlier[key]
        for key in (
            "preflight",
            "pens",
            "course",
            "initial",
            "parameters",
            "presentations",
            "grid",
            "steps",
        )
    )
    prior = hand.read("hands", s.STOCK)
    assert all(
        pred[key] == prior[key]
        for key in ("course", "initial", "parameters", "grid", "steps")
    )
    panel = s.read("pens", pred["pens"])["population"]
    return panel, {"hands": s.STOCK, "pressure": pred["earlier"], "predict": prediction}


def system(name, pin):
    cam = observed_failures.Camera.reuse(ref.load(s.GLASS))
    assert cam.mode == "look"
    if name == "hands":
        weights = hand.read("hands", pin)
        assert cam.camera.release == weights["files"]["hands.safetensors"]
    elif name in s.ARMS:
        weights = s.read(name, pin)
        path = s.file(weights, name + ".safetensors")
        net = cam.camera.network
        net.load_state_dict(load(path.read_bytes()), strict=True)
        assert all(torch.isfinite(v).all() for v in net.state_dict().values())
        cam.camera.release = c.sha(path)
    else:
        raise KeyError(name)
    assert not cam.camera.network.training and all(
        not p.requires_grad for p in cam.camera.network.parameters()
    )
    return sc.Reader.load(sensor=cam, device="cpu", graphs=False)


def full(pop, name):
    return sum(EARLIER.values()) * 2 + pop["selected"] * (4 + int(name == "hands"))


def schedule(pop, name, rebuild=False):
    rows = data.inputs(pop)
    with ZipFile(s.file(pop, data.PICTURES)) as z:
        for row, face, images in data.images(pop, rows, check=rebuild):
            j = row["ordinal"]
            view = face + "_original"
            donor = row["donor"]
            blob = rows[donor]["media"][face][0]
            other = z.read(blob)
            assert c.digest(other) == blob and other != images[0]
            yield "intact", False, j, (row, view, "stream", images[0], images[1:])
            yield "other", True, donor, (row, view, "displaced", other, images[1:])
    if name == "hands":
        for row in rows:
            yield (
                "typed",
                False,
                row["ordinal"],
                (row, "plain", "clean", row["passage"], row["questions"]),
            )
    stats = {}
    for group, changed, read, req in old.schedule(stats, rebuild):
        if group in EARLIER:
            assert not changed
            yield group, False, read, req


def answer(pop, name, reader, put, count, clock):
    tic = perf_counter()
    for i, (group, displaced, index, req) in enumerate(schedule(pop, name)):
        row = old.earlier.old.e.source.run_case(reader, *req, put, lambda: None)
        count["sessions"] += 1
        count.update(a["stop"] for a in row["events"])
        clock[group] += row["seconds"]
        yield dict(
            row,
            group=group,
            read=index,
            displaced=displaced,
            method=name if group != "typed" else "typed",
        )
        if not (i + 1) % 20:
            print(
                name,
                group,
                i + 1,
                full(pop, name),
                round(perf_counter() - tic, 2),
                flush=True,
            )


@torch.inference_mode()
def main(name, pin):
    stage = READS[name]
    t, b = s.begin(stage, *bindings(), c.check(s.path("predict"), pin))
    panel, models = selection(pin)
    pop = s.read("population", panel)
    sources = data.paper.material()
    assert pop["fonts"] == sources
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    tic = perf_counter()
    reader = system(name, models[name])
    loader = perf_counter() - tic
    logs = stage + "-" + LOG
    pixels = stage + "-" + ZIP
    counter, clock = Counter(), Counter()
    blobs = set()
    tic = perf_counter()
    with ZipFile(s.W / pixels, "x") as z:

        def put(raw, compact=False):
            key = c.digest(raw)
            if key not in blobs:
                z.writestr(
                    key, raw, compress_type=ZIP_DEFLATED if compact else ZIP_STORED
                )
                blobs.add(key)
            return key

        log = c.rows(s.W / logs, answer(pop, name, reader, put, counter, clock))
    seconds = perf_counter() - tic
    assert (
        counter["sessions"] == full(pop, name)
        and counter["complete"] + counter["unavailable"] == 2 * counter["sessions"]
    )
    assert data.paper.material() == sources
    s.finish(
        stage,
        t,
        b,
        prediction=pin,
        population=panel,
        name=name,
        model=models[name],
        reader=old.earlier.old.e.source.p.ROOT,
        network=reader.sensor.camera.release,
        strength=reader.sensor.step,
        log=logs,
        archive=pixels,
        files={logs: log, pixels: c.sha(s.W / pixels)},
        traffic=counter,
        groups=clock,
        load=loader,
        seconds=seconds,
        blobs=len(blobs),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
