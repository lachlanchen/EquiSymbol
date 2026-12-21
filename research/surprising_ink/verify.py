"""Verify every input and suggested replacement in both faces before target access."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import math
import struct
import sys
from zipfile import ZipFile

import cv2
from PIL import Image
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import gap_decision as g
from . import study as s, emit
from .study import c


def decode(tile):
    with Image.open(BytesIO(tile)) as image:
        if image.format != "PNG" or image.mode != "RGBA":
            raise ValueError("Lossless originals required")
        a = Glyph.from_image(image)
    return a


def seen_line(keys, table):
    h = sha256()
    for key in keys:
        cell = table[key]
        h.update(struct.pack("<II", cell.width, cell.height))
        h.update(cell.rgba)
    return h.hexdigest()


def check_line(out, source, face, table, ids):
    if (
        out["id"] != source["id"]
        or out["face"] != face
        or out["length"] != len(source["source"])
    ):
        raise ValueError("Reading order")
    try:
        cells = g.print_cells(source["source"], face)
    except (ValueError, OSError):
        if out["failure"] != "no_print" or "arms" in out:
            raise ValueError("Unrecorded input failure")
        return Counter(failed=1)
    if "failure" in out:
        raise ValueError("False failure")
    ks = out["ink"]
    if [c.digest for c in cells.cells] != ks or out["addresses"] != [
        ids[face, k] for k in ks
    ]:
        raise ValueError("Physical input mismatch")
    original = seen_line(ks, table)
    if original != out["source"] or set(out["arms"]) != set(g.ARMS):
        raise ValueError("Incomplete answer set")
    stats = Counter(read=1, cells=len(ks))
    for tag, pred in out["arms"].items():
        proposed = pred["offer"]
        edited = ks.copy()
        apply = False
        if proposed:
            site = proposed["site"]
            k = proposed["ink"]
            if (
                not 0 <= site < len(ks)
                or k == ks[site]
                or not ids[face, k]
                or not ids[face, ks[site]]
                or int(proposed["address"]) != ids[face, k]
            ):
                raise ValueError("Invalid replacement")
            edited[site] = k
            stats[tag + "_options"] += 1
            z = proposed["log_odds"]
            apply = z > 0
            if not math.isfinite(z) or apply != proposed["accepts"]:
                raise ValueError("Invalid odds decision")
            if apply:
                stats[tag + "_actions"] += 1
        here = seen_line(edited, table)
        if pred["output"] != (here if apply else original) or pred["forced"] != here:
            raise ValueError("Reading does not reconstruct")
        stats["actions_checked"] += 2
    return stats


def main(pin):
    t = s.begin("verified")
    cv2.setNumThreads(1)
    p, b = s.load("emit", pin)
    a, pa = s.load("meaning", p["meaning"])
    q, pq = s.load("train-data", a["data"])
    e, pe = s.load("enrol", q["enrol"])
    links = pa | pe | pq | b | s.bindings(s.P / "verify.py")
    s.check(p["files"], emit.ANSWERS)
    palette = g.Palette.open(c.check(emit.DATA / "atlas.npz", q["files"]["atlas.npz"]))
    table = {}
    names = {}
    with ZipFile(emit.ANSWERS / "tiles.zip") as z:
        for f in z.infolist():
            item = decode(z.read(f))
            key = item.digest
            if key in table or f.filename != key + ".png":
                raise ValueError("Invalid tile store")
            table[key] = item
            for face in (0, 1):
                names[face, key] = palette.read(item, face)
    if len(table) != p["measurements"]["tiles"]:
        raise ValueError("Tile count")
    ledger = c.consume(
        emit.ANSWERS / "responses.jsonl.gz", p["files"]["responses.jsonl.gz"]
    )
    summary = {}
    for face, name in enumerate(emit.STYLES):
        info = Counter()
        rows = c.consume(
            emit.ORIGINAL / "reading.jsonl.gz", e["files"]["reading.jsonl.gz"]
        )
        for row in rows:
            info.update(check_line(next(ledger), row, face, table, names))
        if (
            info["failed"] + info["read"] != e["lemon"]["rows"]
            or info["actions_checked"] != 8 * info["read"]
        ):
            raise ValueError("Incomplete pixel records")
        summary[name] = dict(info)
        print(name, dict(info), flush=True)
    if next(ledger, None) is not None:
        raise ValueError("Unexpected answers")
    s.finish(
        "verified",
        t,
        links,
        emit=pin,
        files=p["files"],
        enrol=q["enrol"],
        model=a["data"],
        checked=summary,
        tiles=len(table),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
