"""A sheet of glyphs with reversible layout, independent of its transcription.

A receiver obtains only rectangles, the sheet geometry and a packet of
pictures. Rectangles are drawn in the positions selected by the camera.
Use in research on horizontal Chinese multiple-choice forms.
"""

from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import json

import numpy as np
import torch
from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png
from equisymbol.visible_reply import Carrier
from equisymbol.camera_intervals import source_cuts
from equisymbol.ink_span import camera
from . import network, optics, runtime


def digest(x):
    return sha256(x).hexdigest()


def image_bytes(path, limit):
    info = Path(path)
    if not info.is_file() or info.stat().st_size > limit:
        raise ValueError("File missing or too large")
    return info.read_bytes()


@dataclass(frozen=True)
class Sheet:
    page: Image.Image
    cells: tuple
    packet: bytes
    geometry: dict


def restore(geometry, packet):
    """An explicit rectangle is required for each mark, including repetitions."""
    if geometry.get("format") != "eqg-sheet-1" or digest(packet) != geometry["eqg"]:
        raise ValueError("Packet and page description disagree")
    w, h = geometry["size"]
    if (
        not all(
            isinstance(k, int) and not isinstance(k, bool) and 0 < k <= 16384
            for k in (w, h)
        )
        or w * h > 32000000
    ):
        raise ValueError("Invalid page dimensions")
    dest = Image.new("L", (w, h), 255)
    cells = tuple(tuple(x) for x in geometry["cells"])
    raw = Carrier.receive(lexicon(), packet).ink
    if not 0 < len(raw) == len(cells) <= 512:
        raise ValueError("Incomplete list of mark positions")
    old = None
    for (x, y, r, z), mark in zip(cells, raw.cells, strict=True):
        if not (
            all(isinstance(k, int) and not isinstance(k, bool) for k in (x, y, r, z))
            and 0 <= x < r <= w
            and 0 <= y < z <= h
            and (r - x, z - y) == (mark.width, mark.height)
        ):
            raise ValueError("Invalid position")
        if old and (
            y < old[0]
            or (y == old[0] and (old[1] != z or x < old[2]))
            or (y > old[0] and y < old[1])
        ):
            raise ValueError("Rectangles overlap or are out of order")
        old = y, z, r
        pixels = mark.pixels()
        if not np.all(pixels[:, :, 3] == 255) or not np.all(
            pixels[:, :, 0:1] == pixels[:, :, :3]
        ):
            raise ValueError("A form packet needs opaque grayscale marks")
        dest.paste(mark.original().convert("L"), (x, y))
    if digest(png(dest)) != geometry["sheet"]:
        raise ValueError("Restoring the marks did not reproduce the page")
    return Sheet(dest, cells, packet, geometry)


def unpack(folder):
    folder = Path(folder)
    meta = json.loads(image_bytes(folder / "sheet.json", 128 << 10))
    return restore(meta, image_bytes(folder / "sheet.eqg", 24 << 20))


def transmit(gray, scan):
    cells = tuple(box for field in scan.cells for box in field)
    bank = Folio(tuple(Glyph.from_image(gray.crop(box)) for box in cells))
    msg = Carrier.make(lexicon(), bank).payload
    spec = dict(
        format="eqg-sheet-1",
        size=list(gray.size),
        cells=[list(p) for p in cells],
        sheet=digest(png(gray)),
        eqg=digest(msg),
    )
    return restore(spec, msg)


def fringe(gray, cells):
    """Keep faint resampling lobes outside the optical strip, never join lines.

    A detached dark stroke in a gutter may indicate an undetected line.
    Leave it for transmit to reject. Only lift pale rows within a fifth
    of the estimated pitch, on each side of the optical boundary.
    """
    runs = [
        (t, z, list(g))
        for (t, z), g in groupby(cells, key=lambda box: (box[1], box[3]))
    ]
    dark = np.asarray(gray).min(axis=1)
    result = []
    for i, (top, end, row) in enumerate(runs):
        reach = max(1, (end - top) // 5)
        start = max(top - reach, (runs[i - 1][1] + top) // 2 if i else 0)
        limit = min(
            end + reach,
            (end + runs[i + 1][0]) // 2 if i + 1 < len(runs) else gray.height,
        )
        a = np.flatnonzero(dark[start:top] != 255)
        b = np.flatnonzero(dark[end:limit] != 255)
        if a.size and dark[start:top].min() >= 168:
            top = start + int(a[0])
        if b.size and dark[end:limit].min() >= 168:
            end += 1 + int(b[-1])
        result.extend((x, top, r, end) for x, _, r, _ in row)
    return result


def fine_scan(model, page):
    """For unscaled screen captures of single columns with blank lines.

    One physical line corresponds to one or more predicted centres. A
    gap greater than half a normal reading line starts a new field. The
    eye normalises the viewing scale. The answer keeps source pixels.
    """
    cells, queries = camera.geometry(model, page, True)
    if queries is None:
        raise optics.Unreadable("empty")
    cuts = source_cuts(page, fringe(page, cells))
    runs = [(t, z, list(g)) for (t, z), g in groupby(cuts, key=lambda q: (q[1], q[3]))]
    typical = float(np.median([z - t for t, z, _ in runs]))
    groups = []
    bands = []
    for t, z, pieces in runs:
        if not bands or t - bands[-1][1] > typical * 0.5:
            bands.append((t, z))
            groups.append([])
        else:
            bands[-1] = (bands[-1][0], z)
        groups[-1].extend(pieces)
    if not 4 <= len(groups) <= 8:
        raise optics.Unreadable("layout")
    widths = tuple(map(len, groups))
    if sum(widths) + 3 + 2 * (len(groups) - 2) > 512:
        raise optics.Unreadable("overflow")
    return optics.Scan(tuple(bands), tuple(map(tuple, groups)), widths, queries)


@torch.inference_mode()
def view(reader, picture, *, adapt=False):
    gray = camera.gray(picture)
    m = reader.model
    try:
        scan = (fine_scan if adapt else optics.read_scan)(m.optical, gray)
    except optics.Unreadable as err:
        return runtime.failed(err), None
    # Never silently issue a source stream missing a mark.
    try:
        archived = transmit(gray, scan)
    except ValueError:
        return runtime.failed("incomplete_ink"), None
    projected = optics.project(m.optical, m.language, scan.vectors)
    panel = network.plan([scan.widths], reader.mode)
    logits = network.score(m.language, projected, panel)[0].cpu()
    answer = runtime.outcome(gray, scan, logits, panel.work)
    return answer, archived
