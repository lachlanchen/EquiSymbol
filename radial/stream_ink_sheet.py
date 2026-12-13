"""Read the actual intermediate stream on paper, without a font or spelling table.

Each unique mark appears as a minimal lossless RGBA PNG in a scriptless HTML page.
Occurrences refer to the image in the SVG definition bank. No string projections,
vocabulary codes, class guesses or scripts are serialized. Import validates just
this closed format as bytes. It never runs a browser or opens a link.
"""

from __future__ import annotations

from base64 import b64encode, b64decode
import re
from struct import pack, unpack_from
from zlib import compress, crc32, decompressobj, error as zlib_error

import numpy as np
from .stream_folio import Glyph, Folio, size_ok

CELLS = 8192
AREA = 16_000_000
MAX_FILE = 13_500_000
MAX_DOCUMENT = 48_000_000
MAGIC = b"\x89PNG\r\n\x1a\n"


class InvalidPage(ValueError):
    pass


def _chunk(key, data):
    return pack(">I", len(data)) + key + data + pack(">I", crc32(key + data))


def _png(w, h, compressed):
    header = pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return MAGIC + _chunk(b"IHDR", header) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")


def _raster(g):
    pixels = g.pixels()
    plane = np.empty((g.height, 1 + 4 * g.width), dtype=np.uint8)
    plane[:, 0] = 0
    plane[:, 1:] = pixels.reshape(g.height, -1)
    return _png(g.width, g.height, compress(plane.tobytes(), 5))


def _recover(raw, remaining):
    if len(raw) < 57 or not raw.startswith(MAGIC):
        raise InvalidPage("Expected a lossless glyph")
    w, h = unpack_from(">II", raw, 16)
    if not size_ok(w, h) or w * h > remaining or len(raw) > 6 * w * h + 129:
        raise InvalidPage("Object is too large")
    body = raw[41:-16]
    if raw != _png(w, h, body):
        raise InvalidPage("Wrong image structure or checksum")
    decoder = decompressobj()
    n = h * (1 + 4 * w)
    pixels = decoder.decompress(body, n + 1)
    if len(pixels) != n or not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
        raise InvalidPage("Incomplete or overlong pixels")
    grid = np.frombuffer(pixels, np.uint8).reshape(h, 1 + 4 * w)
    if grid[:, 0].any():
        raise InvalidPage("Unexpected image predictor")
    return Glyph(w, h, grid[:, 1:].tobytes())


# Identify the physical carriage mark without looking up the contents of the
# glyph. Retain the arrow in the grid and the underlying stream on every line.
def _line(g):
    if (g.width, g.height) != (32, 32):
        return False
    tile = np.full((32, 32, 4), 255, dtype=np.uint8)
    tile[8:21, 24:26, :3] = 85
    tile[19:21, 7:26, :3] = 85
    for i in range(7):
        tile[19 - i : 21 - i, 6 + i : 8 + i, :3] = 85
        tile[19 + i : 21 + i, 6 + i : 8 + i, :3] = 85
    return g.rgba == tile.tobytes()


def _shape(g):
    w, h = g.width, g.height
    # Tighten white side bearings only in the continuous view. The in-file
    # picture and its natural-size view always have the complete source box.
    if w == h == 32:
        a = g.pixels()
        if (a[:, :, 3] == 255).all() and np.all(a[:, :, :3] == a[:, :, 0:1]):
            occupied = np.flatnonzero((a[:, :, 0] < 255).any(axis=0))
            if not len(occupied):
                return (9, 9, "space")
            left = max(0, int(occupied[0]) - 1)
            right = max(0, 30 - int(occupied[-1]))
            return left, right, "turn" if _line(g) else "letter"
    return 0, 0, "print"


_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>EquiSymbol · Ink</title>
<style>
*{box-sizing:border-box}
body{color:#133633;background:#f2f4f0;margin:0 auto;width:min(100%,55rem);font:14px system-ui,sans-serif;padding:2.2rem 1rem}
header{display:flex;gap:1em;align-items:baseline;justify-content:space-between;border-top:3px solid #176862;padding-top:.8rem}
strong{font-size:17px;letter-spacing:-.4px}
small{color:#4d6461;font-size:12px;font-variant-numeric:tabular-nums}
p{margin:.55rem 0 1.5rem;color:#46615d;line-height:1.55}
input{accent-color:#176862}
label{margin-right:1.1rem;display:inline-block;padding:.35rem 0}
main{background:#fff;margin-top:.9rem;padding:clamp(14px,5vw,3rem);box-shadow:0 3px 18px #2943380a;border:1px solid #d5dfd9;min-height:12rem;font-size:23px;line-height:1.72;overflow-wrap:anywhere}
main svg{display:inline-block;vertical-align:middle;overflow:hidden;width:var(--w);height:var(--h);max-width:100%;margin-left:var(--l);margin-right:var(--r);clip-path:inset(0 var(--cr) 0 var(--cl))}
.print{margin:.16em .2em;border-radius:0}
.turn{display:none}
.defs{position:absolute;width:0;height:0;overflow:hidden}
#zoom:checked~main{font-size:35px}
#cells:checked~main{line-height:1.1}
#cells:checked~main svg{width:2em;height:2em;margin:2px;clip-path:none;outline:1px solid #cfdbd4;display:inline-block}
#cells:checked~main br{display:none}
footer{padding:1rem 0;overflow-wrap:anywhere;font:11px/1.55 ui-monospace,monospace;color:#506862}
@media print{body{width:100%;padding:0;background:white}header,p,input,label,footer{display:none}main{border:0;padding:0;margin:0;box-shadow:none;font-size:13pt}main svg{break-inside:avoid}}
</style></head>
<body>""".encode()

_SPLIT = b"</defs></svg>\n<main>"
_IMAGE = re.compile(
    rb'<image id="g([0-9]{1,4})" width="[0-9]{1,5}" height="[0-9]{1,5}" href="data:image/png;base64,([A-Za-z0-9+/=]+)"/>'
)
_USE = re.compile(rb'<use href="#g([0-9]{1,4})"/>')


def _reference(i, g):
    w, h = g.width, g.height
    left, right, kind = _shape(g)
    if kind == "print":
        a = min(4 / h, 7 / w)
        ew, eh = w * a, h * a
    else:
        ew, eh = 1.0, 1.0
    style = f"--w:{ew:.5f}em;--h:{eh:.5f}em;--l:{-left/w:.6f}em;--r:{-right/w:.6f}em;--cl:{100*left/w:.5f}%;--cr:{100*right/w:.5f}%"
    text = f'<svg aria-hidden="true" class="{kind}" style="{style}" viewBox="0 0 {w} {h}"><use href="#g{i}"/></svg>'
    return (text + ("<br>" if kind == "turn" else "")).encode("ascii")


def _sheet(f, verified_images=None):
    if not isinstance(f, Folio) or not 0 < len(f) <= CELLS:
        raise InvalidPage("Expected a nonempty bounded stream")
    n = 0
    assigned = {}
    imgs = []
    order = []
    refs = []
    for g in f.cells:
        n += g.width * g.height
        if n > MAX_DOCUMENT:
            raise InvalidPage("Split the stream into shorter pages")
        key = g.digest
        if key not in assigned:
            k = assigned[key] = len(imgs)
            raw = _raster(g) if verified_images is None else verified_images[k]
            png = b64encode(raw)
            imgs.append(
                f'<image id="g{k}" width="{g.width}" height="{g.height}" href="data:image/png;base64,'.encode()
                + png
                + b'"/>'
            )
            refs.append(_reference(k, g))
        order.append(assigned[key])
    if sum(g.width * g.height for g in {v.digest: v for v in f.cells}.values()) > AREA:
        raise InvalidPage("Image bank too large")
    caption = f"""<header><strong>EquiSymbol</strong><small>{len(f)} marks / {len(imgs)} images</small></header>
<p>原始字形 &nbsp; Original ink</p>
<input type="checkbox" id="zoom"><label for="zoom">放大 &nbsp; Enlarge</label>
<input type="checkbox" id="cells"><label for="cells">逐字形 &nbsp; Show cells</label>
<svg class="defs" xmlns="http://www.w3.org/2000/svg"><defs>""".encode()
    doc = b"\n".join([_HEAD, caption, *imgs, _SPLIT]) + b"".join(refs[j] for j in order)
    doc += (
        b"</main>\n<footer>SHA-256 &nbsp; "
        + f.fingerprint.encode("ascii")
        + b"</footer>\n</body></html>\n"
    )
    if len(doc) > MAX_FILE:
        raise InvalidPage("Save a shorter selection")
    return doc


def sheet(f):
    return _sheet(f)


def unpack(doc):
    """Read the image table and ordering. Reject any other markup or payload."""
    if not isinstance(doc, bytes) or len(doc) > MAX_FILE or not doc.startswith(_HEAD + b"\n"):
        raise InvalidPage("Choose a saved ink page")
    hi, sep, body = doc.partition(_SPLIT)
    if not sep or len(_USE.findall(body)) > CELLS:
        raise InvalidPage("Missing or oversized mark stream")
    budget = AREA
    imgs = []
    originals = []
    try:
        for row in _IMAGE.finditer(hi):
            if int(row[1]) != len(imgs) or len(imgs) >= CELLS:
                raise InvalidPage("Image order")
            blob = b64decode(row[2], validate=True)
            g = _recover(blob, budget)
            budget -= g.width * g.height
            imgs.append(g)
            originals.append(blob)
        slots = []
        budget = MAX_DOCUMENT
        for label in _USE.finditer(body):
            g = imgs[int(label[1])]
            budget -= g.width * g.height
            if budget < 0:
                raise InvalidPage("Oversized drawing sequence")
            slots.append(g)
        f = Folio(tuple(slots))
        if _sheet(f, originals) != doc:
            raise InvalidPage("This ink page has changed")
        return f
    except (IndexError, ValueError, zlib_error) as e:
        raise InvalidPage("Damaged image stream") from e


def main():
    from argparse import ArgumentParser
    from pathlib import Path
    from .stream_sign_readings import native
    from .stream_exchange import loads, dumps

    cli = ArgumentParser(
        description="Print an .eqg without reading its letters, or put a printed stream back into the native format."
    )
    cli.add_argument("file", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()
    if a.file.stat().st_size > MAX_FILE:
        raise InvalidPage("Split the input")
    raw = a.file.read_bytes()
    joint = native()
    if a.file.suffix == ".eqg":
        f = joint.read(loads(raw, joint)).cells
        payload = sheet(f)
    elif a.file.suffix == ".html":
        f = unpack(raw)
        payload = dumps(joint.encode(f))
    else:
        raise InvalidPage("Expected HTML or EQG")
    with a.output.open("xb") as out:
        out.write(payload)
    print(len(f), f.fingerprint)


if __name__ == "__main__":
    main()
