"""Choose a character view on development pages, then record the same prior tests."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from radial.glyph_steady import SteadyCamera
from radial.stream_caption import CaptionReader
from radial.stream_print_label import PrintLabels, decide
from radial.stream_folio import Folio
from research.stream_roll import load
from research.train_stream_caption import plates, match, verify, LOCAL, OUT, read, write, sha, PIN
from research.stream_caption_pages import acquire, inputs, labeled
from research.train_stream_column import expense
from research.emit_stream_caption import DECISIONS, FREEZE

PUBLIC = OUT / "open"
CONFIG = PUBLIC / "settings.json"
DRY = LOCAL / "open-dev.json"
DEC = LOCAL / "open.json"
SEALED = PUBLIC / "freeze.json"
PREVIOUS = "eaf9aecefe6c008f18d4017fad9d9ae3f2c8a12b38b5dbb89abb7bd1b4931340"
PRED = "fa71a35cca914d10f2dd9270f1c8b271585e43064c90ba482fdb3d14f592aaf4"
MODEL = "14b5d908b6af9f5a3b78cbd73010945529c1703f842b3fcf3d47eb550304a0d2"
GROUPS = ("test", "new")
STRETCH = (0.86, 0.93, 1.0, 1.1)
GRID = (0.70, 0.80, 0.90, 0.95, 0.98, 0.995)
CAMERA = Path("evidence/stream-v1/optical-lock.json")
OPTICAL = "fbb2e9f7d7414d94ca16c5a7ec75b3169d54a50eb67dba64419718ef85ef0341"


def start():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    card = verify(MODEL)
    if (
        sha(OUT / "result.json") != PREVIOUS
        or sha(FREEZE) != PRED
        or sha(DECISIONS) != read(FREEZE)["decisions"]
        or sha(CAMERA) != OPTICAL
    ):
        raise ValueError("Wrong optical evidence")
    net = CaptionReader.load(LOCAL / "caption.safetensors", card["caption"])
    camera = load(SteadyCamera)
    return camera, net, plates()


def links():
    return {
        str(p): sha(p)
        for p in (
            CAMERA,
            "radial/stream_letter.py",
            "radial/stream_imprint.py",
            "radial/stream_print_label.py",
            "research/read_stream_caption.py",
            "tests/test_stream_imprint.py",
            "tests/test_stream_print_label.py",
            PUBLIC / "design.md",
            OUT / "result.json",
            FREEZE,
            OUT / "fit.json",
        )
    }


def sample(g):
    return dict(digest=g.digest, box=g.box)


def measure(page, reader):
    records = []
    t0 = time.perf_counter()
    opened = reader(page)
    elapsed = time.perf_counter() - t0
    for response in opened:
        letters = response.letters
        for glyph in (response.strip, *letters.cells):
            if glyph:
                assert glyph.rgba == page.plane.crop(glyph.box).convert("RGBA").tobytes()
        if len(letters):
            stream = Folio.join(list(letters.pages()))
            assert stream.fingerprint == letters.fingerprint and not any(c.text for c in stream.cells)
        records.append(
            dict(
                index=response.index,
                whole=asdict(response.whole),
                open=response.open,
                label=response.label,
                origin=response.origin,
                strip=sample(response.strip) if response.strip else None,
                letters=[sample(c) for c in letters.cells],
                lower=response.lower,
                upper=response.upper,
                groups=response.groups,
            )
        )
    return records, elapsed


def calibrate():
    if CONFIG.exists():
        raise FileExistsError(CONFIG)
    t, c = time.perf_counter(), time.process_time()
    cam, base, book = start()
    logs = []
    data = {k: [] for k in STRETCH}
    for r, refs in labeled("dev", PIN):
        page = book.read(acquire(r))
        expected = {
            j: refs[i][1] for i, j, s in match([r[0] for r in refs], [b.box for b in page.items])
        }
        for k in STRETCH:
            replies, elapsed = measure(page, PrintLabels(cam, base, 0.90, k))
            logs.append(dict(id=r["id"], png=r["png"], stretch=k, replies=replies, seconds=elapsed))
            for rec in replies:
                data[k].append((rec, expected.get(rec["index"])))
    trials = []
    for k, rows in data.items():
        for threshold in GRID:
            joint = Counter()
            for record, s in rows:
                opened = record["open"]
                answer, _ = decide(record["whole"]["label"], opened, record["lower"], threshold)
                joint.update(
                    count=1,
                    open_hit=int(opened == s),
                    correct=int(answer == s),
                    wrong=int(bool(answer) and answer != s),
                    kept=int(bool(answer)),
                )
            trials.append(dict(stretch=k, threshold=threshold, **joint))

    def key(h):
        return (h["correct"] - 5 * h["wrong"], h["open_hit"], -h["threshold"], -abs(h["stretch"] - 1))

    choice = max(trials, key=key)
    write(DRY, logs)
    write(
        CONFIG,
        dict(
            bindings=links(),
            development=sha(DRY),
            trials=trials,
            choice=choice,
            selection="Maximize correct minus five times wrong, then correct whole spellings, lower confidence cutoff, aspect near one.",
            cost=expense(t, c),
        ),
    )
    print("choice", choice, sha(CONFIG))


def freeze(pin):
    if SEALED.exists() or DEC.exists():
        raise FileExistsError(SEALED)
    if not pin or sha(CONFIG) != pin or read(CONFIG)["bindings"] != links():
        raise ValueError("Unverified operating threshold")
    t, c = time.perf_counter(), time.process_time()
    cam, base, book = start()
    reader = PrintLabels.load(cam, base, CONFIG, pin)
    data = {}
    old = read(DECISIONS)
    for part in GROUPS:
        pages = []
        for r, last in zip(inputs(part), old[part], strict=True):
            assert r["id"] == last["id"] and r["png"] == last["png"]
            if not last["indices"]:
                continue
            page = book.read(acquire(r))
            assert page.cells.fingerprint == last["glyphs"]
            records, elapsed = measure(page, reader)
            assert [q["index"] for q in records] == last["indices"]
            assert [q["whole"]["label"] for q in records] == last["arms"]["caption"]
            assert np.array_equal(
                [q["whole"]["confidence"] for q in records], [q["confidence"] for q in last["captions"]]
            )
            pages.append(dict(id=r["id"], png=r["png"], replies=records, seconds=elapsed))
        data[part] = pages
        print(part, len(pages))
    write(DEC, data)
    write(SEALED, dict(bindings=links(), config=pin, decisions=sha(DEC), cost=expense(t, c)))
    print("sealed", sha(SEALED))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step")
    arg = p.parse_args()
    if arg.step == "dev":
        calibrate()
    else:
        freeze(arg.step)
