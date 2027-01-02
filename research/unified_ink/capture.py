"""Acquire both camera views of the same print, with no answer key."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import cv2
import numpy as np
import torch

from equisymbol.paired_stream import PairedStrip, parts
from equisymbol.letter_parts.camera import picture
from equisymbol.unified_ink import optics
from equisymbol.coherent_reading.reader import Reader
from equisymbol.pictured_reading import desk
from research.ink_pressure import study as prior, reserve
from . import study as s
from .study import c

CAMERAS = ("strokes", "rows")
SOURCES = "fields.jsonl.gz"
FILES = "readings.zip"
NAMES = ("p", "q0", "q1")
CODE = [
    s.R / "capture.py",
    prior.R / "reserve.py",
    prior.R / "paper.py",
    prior.R / "study.py",
    "equisymbol/letter_parts/camera.py",
    "equisymbol/letter_parts/port.py",
    "equisymbol/pictured_reading/desk.py",
    "equisymbol/paired_stream.py",
    "equisymbol/coherent_reading/reader.py",
    "equisymbol/column_reading/scan.py",
    "equisymbol/local_glance.py",
    "equisymbol/day/glance.py",
    "equisymbol/day/surrounding.py",
    "equisymbol/day/styles.py",
    "equisymbol/observed_failures.py",
    "equisymbol/paired_capture.py",
    "equisymbol/stream_camera.py",
    "tests/test_unified_optics.py",
]


def get(z, key):
    if key is None:
        return None
    raw = z.read(key + ".eqr")
    if c.digest(raw) != key:
        raise ValueError("Changed reading")
    return raw


def originals(pin, seen):
    if pin != optics.CHECK:
        raise ValueError("Unknown paired selection")
    signed = prior.read("check", pin)
    result = prior.read("result", signed["result"])
    freeze = prior.read("freeze", result["freeze"])
    assert freeze["readings"]["pressure"] == seen
    plan = prior.read("population", freeze["population"])
    assert plan["selected"] == 128 and signed["application"] == "pressure"
    source = prior.read("varied", seen)
    assert (
        source["population"] == freeze["population"]
        and source["network"] == optics.NETWORK
    )
    logs = {}
    for v in prior.rows(source, source["log"]):
        if v["group"] == "intact":
            key = (v["position"], v["view"].removesuffix("_original"))
            assert key not in logs and v["read"] == v["position"]
            # Keep only source bindings. No answer word or location is consulted.
            pairs = []
            for e in v["events"]:
                assert e["stop"] == "complete"
                p = (e["page"]["sha"], e["cuts"])
                if pairs:
                    assert pairs[0] == p
                else:
                    pairs.append(p)
                pairs.append((e["question"]["sha"], e["query_cuts"]))
            logs[key] = (v["source"], *v["questions"]), pairs
    assert len(logs) == 256
    return freeze["population"], plan, logs


def confirm(pair, cuts, expected):
    key, slots = expected
    if (
        c.digest(parts(pair)[1]) != key
        or c.digest(np.asarray(cuts, "<i4").tobytes()) != slots
    ):
        raise ValueError("Replayed pictures differ from the earlier optical record")


def entry(code, raw, view, reader, stored, save):
    tick = perf_counter()
    if code == "strokes":
        record = view.field(raw)
        cuts = record.site["cuts"]
        eqr = record.packet
        confirm(eqr, cuts, stored)
    elif code == "rows":
        image = picture(raw)
        try:
            r, m = desk.locate(reader, image, "rows")
            if r is None:
                r = reader.read(image)
            eqr = r.eqr
            cuts = m["cuts"] if m else None
        except ValueError:
            return dict(packet=None, cuts=None, size=0, seconds=perf_counter() - tick)
    elif code == "typed":
        eqr = reader.read(raw).eqr
        cuts = None
    else:
        raise KeyError(code)
    n = len(PairedStrip.loads(eqr))
    if cuts is not None:
        assert n == len(cuts)
    duration = perf_counter() - tick
    return dict(packet=save(eqr), cuts=cuts, size=n, seconds=duration)


@torch.inference_mode()
def main(pin, source):
    t, b = s.begin(
        "capture",
        *CODE,
        c.check(prior.path("check"), pin),
        c.check(prior.path("varied"), source),
    )
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    pop, d, status = originals(pin, source)
    pages = reserve.inputs(d)
    outputs = []
    counts = {a: Counter() for a in (*CAMERAS, "typed")}
    seen = set()
    times = {}

    def run(f):
        with ZipFile(f, "w") as z, Reader() as original:
            times["original"] = dict(model=original.model, version=original.patch)
            start = perf_counter()
            view = optics.sensor()
            times["optics_s"] = perf_counter() - start

            def save(blob):
                key = c.digest(blob)
                if key not in seen:
                    z.writestr(
                        ZipInfo(key + ".eqr"),
                        blob,
                        compress_type=ZIP_DEFLATED,
                        compresslevel=1,
                    )
                    seen.add(key)
                return key

            def block(mode, idx, face, images, keys):
                fields = {}
                for k, raw, expected in zip(NAMES, images, keys, strict=True):
                    v = entry(mode, raw, view, original, expected, save)
                    counts[mode].update(
                        fields=1,
                        missing=int(not v["packet"]),
                        unlocated=int(v["cuts"] is None),
                        marks=v["size"],
                        seconds=v["seconds"],
                    )
                    fields[k] = v
                outputs.append(dict(mode=mode, i=idx, face=face, fields=fields))

            for row in pages:
                block(
                    "typed",
                    row["ordinal"],
                    "",
                    [row["passage"], *row["questions"]],
                    [None] * 3,
                )
            for j, (row, face, images) in enumerate(reserve.images(d, pages)):
                idx = row["ordinal"]
                sources, expect = status[idx, face]
                assert tuple(map(c.digest, images)) == sources
                for method in CAMERAS:
                    block(method, idx, face, images, expect)
                if j % 20 == 0:
                    print(
                        j,
                        counts["strokes"]["marks"],
                        counts["rows"]["missing"],
                        flush=True,
                    )

    files = {FILES: c.install(s.W / FILES, run)}
    assert counts["strokes"]["fields"] == counts["rows"]["fields"] == 768
    assert (
        len(outputs) == 640
        and counts["typed"]["fields"] == 384
        and counts["strokes"]["unlocated"] == 0
    )
    files[SOURCES] = c.rows(s.W / SOURCES, outputs)
    print(counts, times, flush=True)
    s.finish(
        "capture",
        t,
        b,
        old=pin,
        previous=source,
        population=pop,
        count=counts,
        opener=times,
        network=optics.NETWORK,
        rows=len(outputs),
        files=files,
        unique=len(seen),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
