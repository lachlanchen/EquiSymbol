"""A reusable photograph layer for typed, token and multi-line book input.

Uses the signed filter shipped with the book reader. Node sees one bounded
preview and the filter. Every returned mark is an original RGBA rectangle.
"""

from __future__ import annotations
from base64 import b64decode
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
import subprocess

from PIL import Image, ImageOps

from .correspondence import ends, groups
from .language import Input, Tape
from ..stream_folio import Folio, Glyph, TAG, size_ok
from ..stream_scroll_input import Document

ROOT = Path(__file__).resolve().parents[2]
COEFFICIENTS = "4fff50c05d08445a0faa490436fc42599c442f078edb5130e31d988d3fbeb2f9"
KERNEL = "cc4f16e50684a1ee8c4ba2c431d9e488a78a1a2269fd39500385256f7798a3ef"
BOX_LIMIT = 16384
PROGRAM = r"""
const data=require('node:fs').readFileSync(0);
const [width,height,k,n]=[0,4,8,12].map(i=>data.readUInt32LE(i));
if(width*height>5000000||data.length!==16+k+n+4*width*height) throw Error("frame");
PocketColumn.load(data.subarray(16,16+k),data.subarray(16+k,16+k+n));
const page=PocketColumn.prepare({width,height,rgba:data.subarray(16+k+n)});
const layout=PocketColumn.bands(page);
const bands=PocketColumn.locate(page,layout.bands,true);
process.stdout.write(JSON.stringify({vertical:layout.v, tilt:layout.tilt,
  bands:bands.map(r=>[r.phase.boxes,r.rate.boxes])}));
"""


@lru_cache(1)
def assets(book=ROOT / "docs" / "book.html"):
    """Use only authenticated bytes from the data element. Never execute the HTML."""
    code = ROOT / "radial" / "offline"
    book = Path(book)
    if not 1 <= book.stat().st_size <= 8 << 20:
        raise ValueError("Oversize book reader")
    try:
        obj = json.loads(
            book.read_bytes()
            .split(b'<script type="application/json" id="parameters">', 1)[1]
            .split(b"</script>", 1)[0]
        )
        kernel, state = (b64decode(obj[t], validate=True) for t in ("kernel", "state"))
        if (
            sha256(kernel).hexdigest() != KERNEL
            or sha256(state).hexdigest() != COEFFICIENTS
            or len(state) != 34276 * 4
        ):
            raise ValueError("Unexpected filter")
    except (IndexError, KeyError, TypeError, ValueError) as e:
        raise ValueError("Use the verified book reader") from e
    camera = (code / "camera.js").read_text()
    api = "Object.freeze({ from, segment, resize })"
    if camera.count(api) != 1:
        raise ValueError("Unknown segmentation API")
    camera = camera.replace(
        api, "Object.freeze({ from, segment, resize, characters, binary, runs, splitTall })"
    )
    js = "\n".join(((code / "frame.js").read_text(), camera, (code / "columns.js").read_text(), PROGRAM))
    return js, kernel, state


def scan_image(page):
    """Find both tilings with one filter path. Return boxes in original pixel coordinates."""
    if not size_ok(*page.size) or page.mode != "RGBA":
        raise ValueError("Use one RGBA page up to 32 megapixels")
    width, height = page.size
    small = page
    if width * height > 5_000_000:
        r = (5_000_000 / (width * height)) ** 0.5
        small = page.resize((max(1, int(width * r)), max(1, int(height * r))), Image.Resampling.LANCZOS)
    a, b = small.size
    js, k, s = assets()
    header = struct.pack("<IIII", a, b, len(k), len(s))
    try:
        w = subprocess.run(
            ["node", "-e", js],
            input=header + k + s + small.tobytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
    except FileNotFoundError as e:
        raise ValueError("Install Node 22 to read page images") from e
    except subprocess.TimeoutExpired as e:
        raise ValueError("Page layout took over 30 seconds") from e
    if w.returncode:
        message = next(
            (
                line
                for line in w.stderr.decode(errors="replace").splitlines()
                if line.startswith("Error: ")
            ),
            "Cannot measure page layout",
        )
        raise ValueError(message)
    rec = json.loads(w.stdout)

    def box(v):
        x, y, r, d = v
        if not (0 <= x < r <= a and 0 <= y < d <= b):
            raise ValueError("Measured a crop outside the photograph")
        return round(width * x / a), round(height * y / b), round(width * r / a), round(height * d / b)

    bands = tuple((tuple(map(box, left)), tuple(map(box, right))) for left, right in rec["bands"])
    if any(sum(len(line[j]) for line in bands) > BOX_LIMIT for j in range(2)):
        raise ValueError("Page too long")
    if (
        sum((x1 - x0) * (y1 - y0) for band in bands for view in band for x0, y0, x1, y1 in view)
        > 256_000_000
    ):
        raise ValueError("Crop area exceeds page budget")
    return Layout(
        page, small.size, rec["vertical"], rec["tilt"], bands, sha256(page.tobytes()).hexdigest()
    )


def photo(raw):
    if isinstance(raw, Image.Image):
        if not size_ok(*raw.size) or getattr(raw, "n_frames", 1) != 1:
            raise ValueError("Supply one photograph up to 32 megapixels")
        return ImageOps.exif_transpose(raw).convert("RGBA")
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 24 << 20:
        raise ValueError("Use a photograph of at most 24 MiB")
    with Image.open(BytesIO(raw)) as im:
        return photo(im)


@dataclass(frozen=True)
class Layout:
    image: Image.Image
    preview: tuple[int, int]
    vertical: bool
    tilt: float
    bands: tuple
    pixels: str

    def check(self):
        if sha256(self.image.tobytes()).hexdigest() != self.pixels:
            raise ValueError("The measured page changed")

    def crop(self, box):
        return Glyph.from_image(self.image.crop(box))

    def stream(self, view="phase"):
        self.check()
        ix = ("phase", "rate").index(view)
        pictures = []
        index = []
        for line, band in enumerate(self.bands):
            boxes = band[ix]
            if not boxes:
                continue
            visual = Folio(tuple(self.crop(box) for box in boxes))
            i = len(pictures)
            pictures.extend(visual.cells)
            stop = len(pictures)
            index.append(
                dict(
                    original=0,
                    kind="image",
                    start=i,
                    stop=stop,
                    boxes=boxes,
                    origins=list(range(i, stop)),
                    source=self.pixels,
                    visual=visual.fingerprint,
                    mode="columns" if self.vertical else "lines",
                    line=line,
                    size=self.image.size,
                    preview=self.preview,
                    tilt=self.tilt,
                    view=view,
                )
            )
        if not pictures:
            raise ValueError("No glyphs detected")
        return Tape(Document(tuple(pictures), tuple(index), (None,) * len(pictures)))

    def paired(self, limit=959, *, exact=False):
        """Yield paired, bounded folios. Never split a correspondence at a chunk boundary."""
        if not 1 <= limit <= 959:
            raise ValueError("Use chunks of one to 959 cells")
        self.check()
        x, y, match = [], [], []
        for i, (left, right) in enumerate(self.bands):
            for (a, b), (c, d) in groups(ends(left, right, self.vertical, exact=exact)):
                if max(b - a, d - c) > limit:
                    raise ValueError(f"Band {i} has a group longer than one training example")
                if max(len(x) + b - a, len(y) + d - c) > limit:
                    yield Folio(tuple(x)), Folio(tuple(y)), tuple(match)
                    x, y, match = [], [], []
                x.extend(self.crop(box) for box in left[a:b])
                y.extend(self.crop(box) for box in right[c:d])
                match.append((len(x), len(y)))
        if x:
            yield Folio(tuple(x)), Folio(tuple(y)), tuple(match)


class BookInput(Input):
    """Use the learned page filter on ordinary photos. Framed streams bypass segmentation."""

    def __init__(self, press="shape", *, view="phase"):
        if view not in ("phase", "rate"):
            raise ValueError("Choose phase or rate")
        super().__init__(press)
        self.view = view

    def scan(self, raw):
        im = photo(raw)
        if im.width >= 4 and im.height >= 2 and im.crop((0, 0, 4, 2)).tobytes() == TAG.tobytes():
            raise ValueError("This page already has explicit cell cuts")
        return scan_image(im)

    def stream(self, *parts):
        incoming = []
        for raw in parts:
            if (
                isinstance(raw, Image.Image)
                or isinstance(raw, bytes)
                and not raw.startswith((b"<", b"eqglyph\x01"))
            ):
                im = photo(raw)
                if im.width >= 4 and im.height >= 2 and im.crop((0, 0, 4, 2)).tobytes() == TAG.tobytes():
                    raw = Folio.read(im)
                else:
                    raw = scan_image(im).stream(self.view)
            incoming.append(raw)
        if len(incoming) == 1 and isinstance(incoming[0], Tape):
            return incoming[0]
        return super().stream(*incoming)
