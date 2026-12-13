"""Collect anonymous extension tiles and a removable address book. Never opens a page."""

from __future__ import annotations
from collections import defaultdict
from hashlib import sha256
import io
import sys
import time

import cv2
from fontTools.ttLib import TTFont
import numpy as np
from PIL import ImageFont
import regex

from research.stream_print_bank import paint, LABELS
from research.stream_legend import sha, read, write, ROOT, EVIDENCE, FONTROOT
from research.emit_stream_inline import cpu, receipt

PUB = EVIDENCE / "ancient/manuscripts/reading"
PRIVATE = ROOT / "ancient/manuscripts/reading"
DATA = PUB / "sources.json"
TILES = PRIVATE / "faces.npz"
BOOK = PRIVATE / "alphabet.txt"
REG = "4ac84794d8ea74c038500226ef2a3cfb0fe385de3d673c1c97037208b219fa35"
RELEASE = "https://github.com/nomfoundation/font/releases/download/v5.20/NomNaTong-Regular.ttf"
NOTICE = "https://raw.githubusercontent.com/nomfoundation/font/v5.20/LICENSE"
INPUTS = (
    (
        PRIVATE / "NomNaTong-Regular.ttf",
        "67a1a68a85566275bbbf72b3501714bbe24628e74f1762ea812a5bd3a8d606e1",
    ),
    (
        FONTROOT / "truetype/hanazono/HanaMinA.ttf",
        "7ca87559414474848fc513a8d8eb42d5b0f8194c30c2abdfbfedff5398ec88d7",
    ),
    (
        FONTROOT / "truetype/hanazono/HanaMinB.ttf",
        "829543436cdf7b4c6730e2af5806fa406f8ddf0d4b656e0cd49c58d4db1c8d3c",
    ),
)
PRIOR = 21760


def bindings():
    cuts = {p.name: pin for p, pin in INPUTS}
    for p, pin in (
        *INPUTS,
        (PUB / "plan.md", REG),
        (PRIVATE / "LICENSE", "5a96128ab441fd6df1ca8aa48a7223dfa3c4bd2c001262712373698bb24e8e72"),
        (LABELS, "7b7a4de6808ab5ea93f594e45493fa6024cc73bcbfc1cea504ca6c42de1208d3"),
    ):
        if sha(p) != pin:
            raise ValueError(f"Unexpected source {p.name}")
    return dict(
        fonts=cuts,
        license=sha(PRIVATE / "LICENSE"),
        earlier=sha(LABELS),
        plan=REG,
        producer=sha(__file__),
        paint=sha("research/stream_print_bank.py"),
    )


def addresses(prior, sets):
    """The short bank is a prefix of the broad one. Preserve the old permutation."""
    if not prior or len(prior) != len(set(prior)):
        raise ValueError("check existing address book")
    known = set(prior)
    names = list(prior)
    ends = []
    for chars in sets:
        extra = sorted(set(chars) - known, key=lambda c: sha256(("nom/append/1/" + c).encode()).digest())
        names.extend(extra)
        known.update(extra)
        ends.append(len(names))
    return "".join(names), ends


def maps(p):
    b = p.read_bytes()
    with TTFont(io.BytesIO(b), lazy=True) as font:
        vals = {
            chr(n)
            for n, g in font.getBestCmap().items()
            if font.getGlyphID(g) > 0 and regex.fullmatch(r"\p{Unified_Ideograph}", chr(n))
        }
    return vals, ImageFont.truetype(io.BytesIO(b), 64, layout_engine=ImageFont.Layout.BASIC)


def crop(font, c):
    x = font.getmask(c, "L")
    if x.size[0] == 0 or x.size[1] == 0:
        return None
    return paint(np.frombuffer(bytes(x), np.uint8).reshape(x.size[::-1]))


def read_assets(external, *, names=False):
    if not __debug__ or sha(DATA) != external:
        raise ValueError("source digest required")
    s = read(DATA)
    if s["bindings"] != bindings() or sha(TILES) != s["pixels"] or sha(BOOK) != s["letters"]:
        raise ValueError("Changed assets")
    book = BOOK.read_text() if names else None
    with np.load(TILES, allow_pickle=False) as f:
        x, idx, face = f["cells"], f["ids"], f["face"]
    assert (
        x.dtype == np.uint8
        and x.shape == (len(face), 48, 48)
        and idx.shape == face.shape
        and s["samples"] == len(idx)
    )
    assert np.all(np.bincount(idx, minlength=s["size"])[PRIOR:] > 0)
    if names:
        assert len(book) == s["size"] == len(set(book)) and book[:PRIOR] == LABELS.read_text()
    return s, x, idx, face, book


def run(pin):
    if not __debug__ or pin != REG:
        raise ValueError("source plan required")
    if DATA.exists():
        raise FileExistsError(DATA)
    start = time.perf_counter()
    cg = cpu()
    b = bindings()
    cv2.setNumThreads(1)
    base = LABELS.read_text()
    assert len(base) == PRIOR
    tables = [maps(p) for p, _ in INPUTS]
    stats = []
    faces = []
    hashes = defaultdict(set)
    for (p, _), (chars, font) in zip(INPUTS, tables, strict=True):
        row = {}
        for c in sorted(chars):
            cell = crop(font, c)
            if cell is None:
                continue
            row[c] = cell
            hashes[sha256(cell.tobytes()).digest()].add(c)
        assert all(a.shape == (48, 48) and a.dtype == np.uint8 for a in row.values())
        stats.append(
            dict(
                file=p.name,
                family=list(font.getname()),
                mapped=len(chars),
                usable=len(row),
                earlier=len(row.keys() & set(base)),
                supplementary=sum(ord(c) > 65535 for c in row),
            )
        )
        faces.append(row)
        print(stats[-1], flush=True)
    book, ends = addresses(base, faces)
    cells = []
    idx = []
    forms = []
    for i, t in enumerate(faces):
        for j, k in enumerate(book):
            if k in t:
                cells.append(t[k])
                idx.append(j)
                forms.append(i)
    raw = np.stack(cells)
    np.savez_compressed(TILES, cells=raw, ids=np.array(idx, np.int32), face=np.array(forms, np.uint8))
    BOOK.write_bytes(book.encode())
    alias = [t for t in hashes.values() if len(t) > 1]
    shapes = {c for t in alias for c in t}
    info = dict(
        bindings=b,
        url=RELEASE,
        notice=NOTICE,
        faces=stats,
        prior=PRIOR,
        sizes=ends,
        samples=len(idx),
        size=len(book),
        distinct_tiles=len(hashes),
        alias_tiles=len(alias),
        alias_characters=len(shapes),
        supplementary=[sum(ord(k) > 65535 for k in book[:v]) for v in ends],
        pixels=sha(TILES),
        letters=sha(BOOK),
        raw=sha256(raw.tobytes()).hexdigest(),
        storage=TILES.stat().st_size + BOOK.stat().st_size,
        cost=receipt(cg, start),
    )
    write(DATA, info)
    s, x, y, f, z = read_assets(sha(DATA), names=True)
    assert (
        np.array_equal(raw, x)
        and np.array_equal(idx, y)
        and np.array_equal(forms, f)
        and z == book
        and s == info
    )
    print(sha(DATA), ends, len(alias), info["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
