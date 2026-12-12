"""Commit page turns, all anonymous streams, references and first choices."""

from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import time
from zipfile import ZipFile, ZIP_STORED

import cv2
import torch

from radial.glyph_steady import SteadyCamera
from radial.stream_column import Column
from radial.stream_plate import PageReader, capture
from radial.stream_routing import PageGate, BookReader, orient
from radial.stream_folio import Folio
from radial.stream_page_series import column_like

from research.stream_roll import load
from research.stream_book_routing import roster, acquire, DIR, OUT, sha, read, write
from research.emit_stream_plates import DECISIONS, transfer
from research.train_stream_plates import CONF, FIT as PLATES
from research.train_stream_column import WEIGHTS, validated_fit, arms, ARM_NAMES, expense
from research.train_stream_routing import SOURCE, SUBJECT, FIT, WEIGHT, links

PROGRAM = "research/emit_stream_routing.py"
OUTPUT = DIR / "answers.json"
PIXELS = DIR / "answers.zip"
FREEZE = OUT / "freeze.json"
SECTIONS = ("test", "control", "new", "other")


def bindings(pin):
    if (
        not pin
        or sha(FIT) != pin
        or read(FIT)["bindings"] != links()
        or read(FIT)["model"] != sha(WEIGHT)
    ):
        raise ValueError("Wrong routing fit")
    if not read(FIT)["selected"]["qualifies"]:
        raise ValueError("Activation threshold failed development")
    keys = [
        PROGRAM,
        "radial/stream_page_series.py",
        "radial/stream_folio.py",
        FIT,
        WEIGHT,
        WEIGHTS,
        PLATES,
    ]
    return {str(k): sha(k) for k in keys}


def box_reply(plane, items):
    original = capture(plane, items)
    frames = list(original.pages(columns=8))
    stream = Folio.join(frames) if frames else Folio(())
    assert stream.fingerprint == original.fingerprint
    transfer(stream)
    for cell, target in zip(stream.cells, items, strict=True):
        assert not cell.suggested and not cell.text
        rect = plane.crop(target.box).convert("RGBA")
        assert cell.rgba == rect.tobytes() and (cell.width, cell.height) == rect.size
    return stream, frames


def main(pin):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if any(f.exists() for f in (FREEZE, OUTPUT, PIXELS)):
        raise FileExistsError("Do not replace a committed cohort")
    t0, c0 = time.perf_counter(), time.process_time()
    prior = bindings(pin)
    detector = PageReader.load(CONF / "reader.json", read(PLATES)["card"])
    book = BookReader(PageGate.load(WEIGHT, read(FIT)["model"]), detector)
    col = Column.load(load(SteadyCamera), WEIGHTS, validated_fit(SUBJECT)["model"])
    previous = {v["id"]: v for v in read(DECISIONS)}
    results = {}
    written = set()
    with ZipFile(PIXELS, "x", compression=ZIP_STORED) as packet:
        for section in SECTIONS:
            results[section] = []
            for i, src in enumerate(roster(section, SOURCE)):
                scan = acquire(src)
                t = time.perf_counter()
                route = book.read(scan)
                elapsed = time.perf_counter() - t
                if route.active:
                    stream, frames = box_reply(route.plane, route.items)
                    assert stream.fingerprint == route.cells.fingerprint
                else:
                    stream, frames = Folio(()), []
                addresses = []
                for binary in frames:
                    code = hashlib.sha256(binary).hexdigest()
                    if code not in written:
                        packet.writestr(code + ".png", binary)
                        written.add(code)
                    addresses.append(code)

                single = route.active and column_like(route.items)
                t = time.perf_counter()
                if single:
                    logits = col.measure(stream)
                    names = arms(col, logits)
                else:
                    names = {arm: [] for arm in ARM_NAMES}
                latency = time.perf_counter() - t
                t = time.perf_counter()
                baseline = detector.read(scan)
                base_seconds = time.perf_counter() - t
                if section in ("test", "control"):
                    prior_case = previous[src["id"]]
                    assert (
                        src["png"] == prior_case["png"]
                        and json.loads(json.dumps(list(map(asdict, baseline)))) == prior_case["items"]
                    )
                t = time.perf_counter()
                rotation = None
                if section == "new":
                    shift = i % 3 + 1
                    rotated = book.read(orient(scan, shift))
                    restored = (rotated.vote.turns + shift) % 4 == 0 and rotated.active
                    if restored:
                        assert rotated.plane.tobytes() == scan.tobytes()
                        assert tuple(baseline) == tuple(rotated.items)
                    check, _ = box_reply(rotated.plane, rotated.items if rotated.active else ())
                    rotation = dict(
                        applied=shift,
                        vote=asdict(rotated.vote),
                        active=rotated.active,
                        restored=restored,
                        cells=len(check),
                        fingerprint=check.fingerprint,
                        seconds=time.perf_counter() - t,
                    )
                results[section].append(
                    dict(
                        id=src["id"],
                        png=src["png"],
                        size=src["size"],
                        baseline=list(map(asdict, baseline)),
                        source_seconds=base_seconds,
                        vote=asdict(route.vote),
                        active=route.active,
                        shape=route.plane.size,
                        items=list(map(asdict, route.items)),
                        single=single,
                        frames=addresses,
                        reply=stream.fingerprint,
                        readings=names,
                        elapsed=elapsed,
                        reading_seconds=latency,
                        rotation=rotation,
                    )
                )
            print(section, len(results[section]), time.perf_counter() - t0, flush=True)
    write(OUTPUT, results)
    with ZipFile(PIXELS, "r") as z:
        assert len(z.namelist()) == len(written)
        for h in written:
            assert hashlib.sha256(z.read(h + ".png")).hexdigest() == h
    assert bindings(pin) == prior
    write(
        FREEZE,
        dict(
            fit=pin,
            source=SOURCE,
            subject=SUBJECT,
            bindings=prior,
            parts={k: len(v) for k, v in results.items()},
            replies=sha(OUTPUT),
            pixels=sha(PIXELS),
            frames=len(written),
            **expense(t0, c0),
        ),
    )
    print("closed", sha(FREEZE), len(written))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fit_sha")
    main(parser.parse_args().fit_sha)
