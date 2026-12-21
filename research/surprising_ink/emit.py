"""Write a response for every publisher input and face before opening any targets."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

from radial.stream_folio import png
from equisymbol.visual_dialogue import gap_decision as g
from research.follow_ink import machine
from research.stream_runtime import job
from . import fetch, study as s
from .study import c
from .train import DATA, weights, permutation

ORIGINAL = s.W / "enrol"
ANSWERS = s.W / "outputs"
BLOCK = 3072
STYLES = ("sans", "serif")
ERRORS = ("pinyin_sam", "pinyin_sim", "stroke")


def restore(main, control, d):
    a, b = s.load("meaning", main)
    o, p = s.load("permutation", control)
    if a["data"] != o["data"] or main != o["control_for"] or a["checks"] != o["checks"]:
        raise ValueError("Models not matched")
    inputs, bb = s.load("train-data", a["data"])
    e, ee = s.load("enrol", inputs["enrol"])
    s.check(inputs["files"], DATA)
    palette = g.Palette.open(DATA / "atlas.npz")
    net = g.Context(palette, d)
    for which, rec in (("meaning", a), ("permutation", o)):
        perm = permutation(which)
        if c.digest(perm.tobytes()) != rec["assignment"]:
            raise ValueError("Letter assignment")
        net.add(which, c.check(weights(which), rec["weights"]), perm)
    # The confusion lists enter only after both training runs have ended.
    tables = [json.loads(fetch.get("confus/" + k + ".json")) for k in ERRORS]
    net.errors(tables)
    with np.load(DATA / "markov.npz") as bank:
        net.counts(bank["un"], bank["bi"])
    return net, e, b | p | bb | ee


class Paint:
    """Store a lossless glyph stream by references to actual PNG tiles.

    Every source and response has a digest of the sequence of visible glyphs,
    independent of rendering metadata, Unicode and predicted positions.
    """

    def __init__(self, palette, archive):
        self.archive = archive
        self.plates = {}
        self.keys = {}
        self.palette = palette

    def identify(self, cell, face):
        key = cell.digest
        if key not in self.plates:
            raw = png(cell.original())
            self.archive.writestr(ZipInfo(key + ".png"), raw)
            self.plates[key] = c.digest(raw)
        if (key, face) not in self.keys:
            self.keys[key, face] = self.palette.read(cell, face)
        return key, self.keys[key, face]


def impression(line):
    h = sha256()
    for cell in line.cells:
        h.update(pack("<II", cell.width, cell.height))
        h.update(cell.rgba)
    return h.hexdigest()


def windows(stream):
    waiting = []
    size = 0
    for row in stream:
        n = len(g.ranges(len(row["source"]), s.MAXLEN)) * s.MAXLEN
        if waiting and size + n > BLOCK:
            yield waiting
            waiting = []
            size = 0
        waiting.append(row)
        size += n
    if waiting:
        yield waiting


def signed(result, line, face, paint):
    if result is None:
        before = impression(line)
        return dict(offer=None, output=before, forced=before)
    after = result.render(line, paint.palette, face, True)
    replacement = after.cells[result.site]
    key, idx = paint.identify(replacement, face)
    if idx != result.predicted:
        raise ValueError("Emitted tile does not read back")
    proposed = impression(after)
    return dict(
        offer=dict(
            site=result.site,
            address=idx,
            ink=key,
            log_odds=result.log_odds,
            accepts=result.accepts,
        ),
        forced=proposed,
        output=proposed if result.accepts else impression(line),
    )


def block(rows, face, net, paint, stats):
    # Feed only anonymous ink to the inventory, and count each failure.
    texts = []
    valid = []
    lines = []
    addresses = []
    for row in rows:
        text = row["source"]
        entry = dict(id=row["id"], face=int(face), length=len(text))
        texts.append(entry)
        stats["records"] += 1
        try:
            line = g.print_cells(text, face)
        except (ValueError, OSError):
            entry["failure"] = "no_print"
            stats["unprintable"] += 1
            continue
        ids = [paint.identify(cell, face) for cell in line.cells]
        index = [z[1] for z in ids]
        entry.update(source=impression(line), ink=[z[0] for z in ids], addresses=index)
        stats["read"] += 1
        stats["positions"] += len(line)
        stats["open"] += index.count(0)
        valid.append(entry)
        lines.append(line)
        addresses.append(index)
    if valid:
        start = machine.now()
        guesses = net.query(addresses, [face] * len(valid))
        stats["scoring_s"] += machine.now() - start
        for i, entry in enumerate(valid):
            entry["arms"] = {
                k: signed(guesses[k][i], lines[i], face, paint) for k in g.ARMS
            }
    yield from texts


def publish(net, meta, archive, stats):
    paint = Paint(net.palette, archive)
    for face, name in enumerate(STYLES):
        t = perf_counter()
        stream = c.consume(
            ORIGINAL / "reading.jsonl.gz", meta["files"]["reading.jsonl.gz"]
        )
        counter = Counter()
        for i, rows in enumerate(windows(stream)):
            yield from block(rows, face, net, paint, counter)
            if i % 64 == 0:
                print(
                    name,
                    i,
                    counter["records"],
                    round(perf_counter() - t, 2),
                    flush=True,
                )
        if counter["records"] != meta["lemon"]["rows"]:
            raise ValueError("Not all input sentences addressed")
        stats[name] = dict(counter, wall_s=machine.now() - t)
    stats["tiles"] = len(paint.plates)
    stats["palette_digest"] = c.digest(json.dumps(paint.plates, sort_keys=True))


def main(main, control):
    t = s.begin("emit", True)
    cv2.setNumThreads(1)
    if ANSWERS.exists():
        raise FileExistsError("Existing outputs")
    first = machine.sample(0)
    stats = {}
    with job(0.94) as run, TemporaryDirectory(dir=s.W) as tmp:
        if run.gpus != (0,):
            raise ValueError("Single owner required")
        start = machine.now()
        net, meta, b = restore(main, control, run.device)
        b.update(
            s.bindings(
                s.P / "emit.py",
                s.M / "gap_decision.py",
                weights("meaning"),
                weights("permutation"),
            )
        )
        stats["restore_s"] = machine.now() - start
        home = Path(tmp) / "outputs"
        home.mkdir(mode=0o700)
        with ZipFile(home / "tiles.zip", "x") as z:
            ledger = c.rows(home / "responses.jsonl.gz", publish(net, meta, z, stats))
        files = {"tiles.zip": c.sha(home / "tiles.zip"), "responses.jsonl.gz": ledger}
        s.check(files, home)
        c.verify(b)
        home.rename(ANSWERS)
        gpu = run.usage()
    last = machine.sample(0)
    s.finish(
        "emit",
        t,
        b,
        meaning=main,
        permutation=control,
        files=files,
        measurements=stats,
        gpu=gpu,
        samples=[first, last],
        whole_board_j=machine.consumed(first, last),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
