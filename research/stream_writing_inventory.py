"""Render the added writing faces with the original sign camera. No held handwriting here."""

from collections import Counter
from hashlib import blake2b, sha256
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
import freetype as ft
from fontTools.ttLib import TTFont
from radial.glyph_sign import center, outline
from radial.glyph_pixels import ink_field
from research.stream_legend import read, write, sha
from research.stream_brush_data import DATA, DEV, TRAIN, LETTERS
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_writing_faces import PUB, LOCAL, restore, location

OLD = "36a48eacc25d9b2bba42df864021d141d89a5779d78d47d4c5db513ea00f0036"
MORE = PUB / "additional.json"
REC = LOCAL / "faces.jsonl.gz"
ARCHIVE = LOCAL / "faces.u8"
INSPECT = LOCAL / "license-panel.png"
CODE = (
    Path(__file__),
    "radial/glyph_sign.py",
    "radial/glyph_pixels.py",
    "research/stream_brush_data.py",
)


def previous():
    if not __debug__ or sha(DATA) != OLD:
        raise ValueError("unknown old sources")
    files = read(DATA)["files"]
    assert sha(LETTERS) == files[LETTERS.name]
    labels = read(LETTERS)
    rows = {r["shape"]: r["label"] for r in load_rows(TRAIN, files[TRAIN.name])}
    cal = {r["shape"] for r in load_rows(DEV, files[DEV.name])}
    assert len(rows) == 488508 and len(cal) == 9055 and not cal.intersection(rows)
    return labels, rows, cal


def code():
    return {Path(k).name: sha(k) for k in CODE}


def tupled(f, c):
    # Uniform unhinted contours, including when font programs cannot run.
    f.load_glyph(c, ft.FT_LOAD_RENDER | ft.FT_LOAD_NO_HINTING | ft.FT_LOAD_NO_BITMAP)
    mask = f.glyph.bitmap
    if not mask.width or not mask.rows or max(mask.width, mask.rows) > 260:
        return None
    if mask.pitch != mask.width or mask.pixel_mode != ft.FT_PIXEL_MODE_GRAY:
        raise ValueError("Expected grayscale outline")
    x = Image.frombytes("L", (mask.width, mask.rows), bytes(mask.buffer))
    ink = Image.new("L", (x.width + 96, x.height + 96), 255)
    inv = x.point(lambda i: 255 - i)
    ink.paste(inv, (48, 48))
    p = center(ink_field(ink))
    if p is None:
        return None
    return p[0]


def identity(tile):
    return blake2b(outline(tile), digest_size=16).hexdigest()


def decide(rows, printed, held):
    key = {}
    for k in rows:
        shape = k["shape"]
        if key.setdefault(shape, k["label"]) != k["label"]:
            key[shape] = None
    seen = set()
    for item in rows:
        u = item["shape"]
        reason = (
            "earlier"
            if u in printed
            else "dev"
            if u in held
            else "conflict"
            if key[u] is None
            else "duplicate"
            if u in seen
            else "add"
        )
        if reason == "add":
            seen.add(u)
        yield reason


def preflight(pin):
    if sha(MORE) != pin:
        raise ValueError("unknown supplement")
    state = read(MORE)
    assert state["programs"] == code() and state["old"] == OLD and state["eligible"]
    for file in (REC, ARCHIVE):
        assert sha(file) == state["files"][file.name]
    return state


def training(pin):
    state = preflight(pin)
    rows = list(load_rows(REC, state["files"][REC.name]))
    data = np.memmap(ARCHIVE, "u1", "r").reshape(-1, 48, 48)
    assert len(rows) == len(data) == state["drawings"]
    assert len(set(row["shape"] for row in rows)) == len(data)
    return rows, data


def build(pin):
    start = time.perf_counter()
    cg = cpu()
    faces = restore(pin)
    LOCAL.mkdir(parents=True, exist_ok=True)
    assert not REC.exists() and not ARCHIVE.exists() and not MORE.exists()
    labels, old, held = previous()
    totals = []
    images = []
    manifest = []
    for face, file in enumerate(faces):
        path = location(file["upstream"], file["file"])
        font = ft.Face(str(path))
        font.set_pixel_sizes(0, 96)
        with TTFont(path, lazy=True) as metadata:
            cmap = metadata.getBestCmap()
            ids = {v: metadata.getGlyphID(v) for v in set(cmap.values())}
            counts = Counter()
            for j, c in enumerate(labels):
                g = cmap.get(ord(c))
                if not g or not ids[g]:
                    counts["outside"] += 1
                    continue
                tile = tupled(font, ids[g])
                if tile is None:
                    counts["blank"] += 1
                    continue
                images.append(tile)
                manifest.append(
                    dict(
                        label=j,
                        c=c,
                        face=face,
                        gid=ids[g],
                        shape=identity(tile),
                        raw=sha256(tile.tobytes()).hexdigest(),
                    )
                )
            print(face, path.name, len(manifest), round(time.perf_counter() - start, 2), flush=True)
            totals.append(counts)
    accepted = []
    panel = Image.new("L", (48 * 8, 48 * len(faces)), 255)
    with ARCHIVE.open("xb") as f:
        for r, tile, reason in zip(manifest, images, decide(manifest, old, held), strict=True):
            count = totals[r["face"]]
            count[reason] += 1
            if reason == "add":
                if count[reason] <= 8:
                    panel.paste(Image.fromarray(255 - tile), ((count[reason] - 1) * 48, 48 * r["face"]))
                f.write(tile.tobytes())
                accepted.append(r)
    panel.save(INSPECT)
    assert all(sum(c.values()) == len(labels) for c in totals)
    files = {REC.name: save_rows(REC, accepted), ARCHIVE.name: sha(ARCHIVE), INSPECT.name: sha(INSPECT)}
    classes = len({r["label"] for r in accepted})
    report = dict(
        upstream=pin,
        freetype=ft.version(),
        em=96,
        hinting=False,
        prior_attempt=dict(
            program="d17fb1a7253e003a69c515cb22aed5c6026a20f578b3639a2834f1969bf2584a",
            cause="FreeType hint program failed at ChenYuluoyan (too many function definitions)",
            published_files=0,
        ),
        old=OLD,
        programs=code(),
        sources=totals,
        drawings=len(accepted),
        classes=classes,
        labels=len(labels),
        eligible=len(accepted) >= 30000 and classes >= 6000,
        files=files,
        cost=receipt(cg, start),
    )
    write(MORE, report)
    print(report["drawings"], classes, sha(MORE))


if __name__ == "__main__":
    build(sys.argv[1])
