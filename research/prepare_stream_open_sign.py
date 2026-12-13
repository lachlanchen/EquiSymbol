"""Check the complete optical input and put only physical corrections in a sidecar."""

from __future__ import annotations

from time import perf_counter
from hashlib import sha256, blake2b
import sys

import numpy as np
from radial.glyph_pixels import ink_field
from radial.glyph_sign import center, outline, H
from research.stream_heritage import TEMP, TARGET, original, roster, read, write, sha
from research.emit_stream_inline import cpu, receipt
from research.stream_open_sign_data import verify, LOCAL, OUT

PREP = OUT / "rasters.json"
SPLITS = ("fit", "dev", "test")
ORIGIN = "60fa962872b15c8f9781e21e5032b13dba5f1958e51532788ae8f6a04922dfac"
PLAN = "4fbc0d113e1c94d972e8760444b67fc8bc27fce8cbf802b776cff81fa3527d03"
OPTICS = [
    "research/prepare_stream_open_sign.py",
    "radial/glyph_pixels.py",
    "radial/glyph_sign.py",
    "research/stream_heritage.py",
    "research/stream_open_sign_data.py",
]


def pixels(part):
    # All three compressed archives contain the same metadata fields. No target is returned.
    assert part in SPLITS
    for row in roster(part):
        yield {k: row[k] for k in ("offset", "size", "sha", "shape")}


def pins():
    assert sha(OUT / "protocol.md") == PLAN
    return {x: sha(x) for x in OPTICS} | {str(OUT / "protocol.md"): PLAN}


def physical(part, pin):
    if not pin or sha(PREP) != pin or pins() != read(PREP)["pins"]:
        raise ValueError("Missing optical provenance")
    q = read(PREP)
    assert q["source"] == ORIGIN
    files = q["inputs"][part]
    for name, d in files.items():
        if sha(TARGET / name) != d:
            raise ValueError("Optical source change")
    item = LOCAL / (part + "-physical.npz")
    if sha(item) != q["sheets"][part]["sealed"]:
        raise ValueError("Damaged camera field")
    adj = np.load(item)
    value = np.memmap(TARGET / (part + ".u8"), dtype="u1", mode="c").reshape(-1, H, H)
    value[adj["rows"]] = adj["canvas"]
    assert sha256(value).hexdigest() == q["sheets"][part]["full"]
    return value


def prepare(part):
    path = LOCAL / (part + "-physical.npz")
    stored = np.memmap(TARGET / (part + ".u8"), dtype="u1", mode="r").reshape(-1, H, H)
    code = np.memmap(TARGET / (part + ".code"), dtype="u1", mode="r").reshape(-1, 128)
    raw = open(TARGET / (part + ".bits"), "rb")
    full = sha256()
    rows = []
    canvas = []
    counts = {}
    with raw:
        for i, r in enumerate(pixels(part)):
            assert raw.tell() == r["offset"]
            im = original(raw, r)
            g = ink_field(im)
            z = center(g)
            if z is None:
                raise ValueError("An enrolled drawing has no foreground")
            tile, _ = z
            assert outline(stored[i]) == code[i].tobytes()
            assert blake2b(code[i], digest_size=16).hexdigest() == r["shape"]
            counts[im.width] = counts.get(im.width, 0) + 1
            if not np.array_equal(tile, stored[i]):
                rows.append(i)
                canvas.append(tile)
            full.update(tile)
        assert i + 1 == len(stored) and not raw.read(1)
    np.savez(
        path,
        rows=np.asarray(rows, dtype=np.int32),
        canvas=np.asarray(canvas, dtype=np.uint8).reshape(-1, H, H),
    )
    return dict(
        sizes=counts, sources=len(stored), altered=len(rows), sealed=sha(path), full=full.hexdigest()
    )


def main(pin):
    t = perf_counter()
    cg = cpu()
    if pin != ORIGIN or PREP.exists():
        raise ValueError("Invalid or superseded registration")
    verify(pin)
    keys = pins()
    files = read(TEMP)["files"]
    inputs = {}
    sheets = {}
    for part in SPLITS:
        names = [part + s for s in (".jsonl", ".u8", ".code", ".bits")]
        assert all(sha(TARGET / k) == files[k] for k in names)
        inputs[part] = {k: files[k] for k in names}
        sheets[part] = prepare(part)
        print(part, sheets[part], flush=True)
    write(PREP, dict(source=pin, pins=keys, inputs=inputs, sheets=sheets, cost=receipt(cg, t)))
    print("verified", sha(PREP), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
