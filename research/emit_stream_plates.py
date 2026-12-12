"""Commit the page sensor, reading control and unlabelled pixel streams."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import os
import resource
import time
from zipfile import ZipFile, ZIP_STORED

import cv2
import numpy as np
import torch

from radial.glyph_steady import SteadyCamera
from radial.stream_capture import cut
from radial.stream_folio import Folio
from radial.stream_plate import PageReader, capture
from radial.stream_raster import Tiles
from research.stream_legend import EVIDENCE
from research.stream_plate_sources import PUBLIC, PRIVATE, RESERVATION, sha, read, write, records
from research.stream_roll import load
from research.train_stream_plates import FIT, CONF, bindings as fit_bindings

LOCK = EVIDENCE / "optical-lock.json"
SEAL = PUBLIC / "freeze.json"
SOURCE = "5232911b46dc0a1a391eeef2be99d3bbfe2329f12c6256a1247de83132296632"
OPTICAL = "fbb2e9f7d7414d94ca16c5a7ec75b3169d54a50eb67dba64419718ef85ef0341"
FILES = (
    "research/emit_stream_plates.py",
    "research/stream_roll.py",
    "radial/stream_plate.py",
    "radial/stream_capture.py",
    "radial/stream_folio.py",
    "radial/stream_symbols.py",
    "radial/stream_raster.py",
    RESERVATION,
    LOCK,
    FIT,
)
DECISIONS = PRIVATE / "decisions.json"
IMAGES = PRIVATE / "replies.zip"


def bindings(pin):
    if sha(FIT) != pin or sha(RESERVATION) != SOURCE or sha(LOCK) != OPTICAL:
        raise ValueError("Missing independent release")
    if read(FIT)["bindings"] != fit_bindings():
        raise ValueError("Changed fit code")
    if any(sha(f) != a for f, a in read(LOCK)["files"].items()):
        raise ValueError("Changed comparison input")
    return {str(f): sha(f) for f in FILES}


def project(boxes, size, deskew, turns):
    """Inverse of stream_capture.upright using pixel-edge coordinates."""
    if not boxes:
        return []
    w, h = size
    a = np.asarray(boxes, np.float64)[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    for n in reversed(range(turns % 4)):
        height = h if n % 2 == 0 else w
        a = np.stack((a[:, :, 1], height - a[:, :, 0]), axis=2)
    if deskew:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), float(deskew), 1.0)
        a = a @ m[:, :2].T + m[:, 2]
    lower = np.maximum(np.floor(a.min(1)), 0).astype(int)
    upper = np.minimum(np.ceil(a.max(1)), [w, h]).astype(int)
    # A cell outside the image is a false positive. Represent it with
    # zero extent. No proposal is silently removed.
    return np.concatenate((lower, np.maximum(upper, lower)), axis=1).tolist()


def old(picture, model, tiles):
    tick = time.perf_counter()
    view = model(picture)
    found = cut(picture, view, tiles)
    wall = time.perf_counter() - tick
    found.verify()
    boxes = [c.box for c in found.folio.cells if c.box is not None]
    turns = int(view.orientation.turns)
    skew = float(view.deskew)
    return dict(
        boxes=boxes,
        original=project(boxes, picture.size, skew, turns),
        turns=turns,
        skew=skew,
        wall=wall,
        positions=len(found.folio),
        digest=found.folio.fingerprint,
    )


def transfer(page):
    order = tuple(range(len(page)))[::-1]
    if not order:
        return
    # Even repeated references and reversal resolve without Unicode.
    ids = order + (order[0],)
    bank, words = page.pointers(ids)
    got, changes = page.dereference(bank, words)
    if any(changes) or tuple(got.cells) != tuple(page.cells[j] for j in ids):
        raise ValueError("Incorrect local reference")


def evaluate(source, image, net, store, saved):
    start = time.perf_counter()
    rows = net.read(image)
    picked = capture(image, rows)
    elapsed = time.perf_counter() - start
    indices = []
    for data in picked.pages(columns=8):
        key = hashlib.sha256(data).hexdigest()
        if key not in saved:
            store.writestr(key + ".png", data)
            saved.add(key)
        indices.append(key)
    return dict(
        id=source["id"],
        png=source["png"],
        part=source["part"],
        book=source["book"],
        size=list(image.size),
        items=list(map(asdict, rows)),
        replies=indices,
        digest=picked.fingerprint,
        wall=elapsed,
    )


def verify_images(row, orig, z):
    stream = Folio.join([z.read(h + ".png") for h in row["replies"]]) if row["replies"] else Folio(())
    if stream.fingerprint != row["digest"]:
        raise ValueError("Different order or pixels")
    for glyph, rec in zip(stream.cells, row["items"], strict=True):
        target = orig.crop(rec["box"]).convert("RGBA")
        if (glyph.width, glyph.height) != target.size or glyph.rgba != target.tobytes():
            raise ValueError("Wrong rectangle")
        if glyph.text is not None or glyph.suggested is not None:
            raise ValueError("Label reached the carrier")
    transfer(stream)
    return len(stream)


def close(pin):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if any(p.exists() for p in (SEAL, DECISIONS, IMAGES)):
        raise FileExistsError("Preserve the native release")
    started = time.monotonic()
    links = bindings(pin)
    tick = time.perf_counter()
    reader = PageReader.load(CONF / "reader.json", read(FIT)["card"])
    restore = time.perf_counter() - tick
    tick = time.perf_counter()
    camera = load(SteadyCamera)
    tiles = Tiles.load()
    comparison = time.perf_counter() - tick
    output = []
    saved = set()
    with ZipFile(IMAGES, "x", compression=ZIP_STORED) as z:
        for part in ("test", "control"):
            for item, img in records(part, SOURCE):
                rec = evaluate(item, img, reader, z, saved)
                if part == "test":
                    rec["camera"] = old(img, camera, tiles)
                output.append(rec)
                if len(output) % 16 == 0:
                    print("read", len(output), time.monotonic() - started)
    assert len(output) == 252
    write(DECISIONS, output)
    ledger = read(DECISIONS)
    n = 0
    with ZipFile(IMAGES, "r") as store:
        assert {h + ".png" for h in saved} == set(store.namelist()) and store.testzip() is None
        for h in saved:
            if hashlib.sha256(store.read(h + ".png")).hexdigest() != h:
                raise ValueError("Broken image")
        v = (r for part in ("test", "control") for r in records(part, SOURCE))
        for (src, img), rec in zip(v, ledger, strict=True):
            if (rec["id"], rec["png"]) != (src["id"], src["png"]):
                raise ValueError("Changed page order")
            n += verify_images(rec, img, store)
    assert links == bindings(pin)
    write(
        SEAL,
        dict(
            bindings=links,
            run=os.environ.get("INVOCATION_ID"),
            fit=pin,
            pages=len(ledger),
            controls=sum(q["part"] == "control" for q in ledger),
            frames=len(saved),
            verified=n,
            reader_seconds=restore,
            camera_seconds=comparison,
            ledger=sha(DECISIONS),
            replies=sha(IMAGES),
            seconds=time.monotonic() - started,
            cpu=time.process_time(),
            peak_kib=resource.getrusage(0).ru_maxrss,
        ),
    )
    print("closed", sha(SEAL), n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fit_sha256")
    close(p.parse_args().fit_sha256)
