"""Turn a photo into anonymous cells with the browser's built-in page layer.

The segmenter receives pixels only. Use EXIF-oriented coordinates. Estimate
rectangles on a bounded preview and cut them out of the original picture.
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import subprocess

from PIL import Image, ImageOps

from .glyph_input import GlyphInput
from .stream_folio import Folio, Glyph, TAG, size_ok

PROJECT = Path(__file__).parent / "offline"
COMMAND = r"""
const bytes=require("node:fs").readFileSync(0);
const w=+process.argv[1],h=+process.argv[2];
if(bytes.length!==4*w*h)throw Error("Wrong image size");
const view={width:w,height:h,rgba:new Uint8Array(bytes.buffer,bytes.byteOffset,bytes.length)};
// The Python reader below rechecks the frame, including exact RGBA padding.
const r=PocketFrame.tagged(view)?{cells:[],lines:null,route:"frame"}:PocketCamera.segment(view);
process.stdout.write(JSON.stringify({mode:r.route,lines:r.lines,boxes:r.cells.map(c=>c.bounds??null)}));
"""


def locations(page):
    w, h = page.size
    if not size_ok(w, h):
        raise ValueError("Oversized image")
    if w * h > 5_000_000:
        factor = (5_000_000 / (w * h)) ** 0.5
        preview = page.resize(
            (max(1, int(w * factor)), max(1, int(h * factor))), Image.Resampling.LANCZOS
        )
    else:
        preview = page
    a, b = preview.size
    program = "\n".join((PROJECT / f).read_text() for f in ("frame.js", "camera.js")) + "\n" + COMMAND
    try:
        job = subprocess.run(
            ["node", "-e", program, str(a), str(b)],
            input=preview.tobytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
    except FileNotFoundError as e:
        raise ValueError("Install Node 22 to use the built-in photo layer") from e
    except subprocess.TimeoutExpired as e:
        raise ValueError("Photo layout took over 30 seconds") from e
    if job.returncode:
        log = job.stderr.decode(errors="replace")
        message = next((s for s in log.splitlines() if s.startswith("Error: ")), None)
        raise ValueError(message or "Could not segment the picture with the built-in page layer")
    info = json.loads(job.stdout)
    method = info["mode"]
    if method == "frame":
        return method, [], info["lines"], preview.size
    if method == "mark":
        return method, [(0, 0, w, h)], 1, preview.size
    if method not in ("columns", "lines") or not 0 < len(info["boxes"]) <= 959:
        raise ValueError("Invalid layout")

    def original(x, y, dx, dy):
        if not (0 <= x < x + dx <= a and 0 <= y < y + dy <= b):
            raise ValueError("Invalid crop")
        return round(w * x / a), round(h * y / b), round(w * (x + dx) / a), round(h * (y + dy) / b)

    return method, [original(*z) for z in info["boxes"]], info["lines"], preview.size


class PageInput(GlyphInput):
    """Text and token inputs keep the normal shaper. Photos need no weights."""

    def part(self, value):
        if not isinstance(value, bytes):
            return super().part(value)
        if not 0 < len(value) <= 24 << 20:
            raise ValueError("Photo limit is 24 MiB")
        with Image.open(BytesIO(value)) as file:
            if not size_ok(*file.size) or getattr(file, "n_frames", 1) != 1:
                raise ValueError("Supply one photo up to 32 megapixels")
            page = ImageOps.exif_transpose(file).convert("RGBA")
        # Check original dimensions before downsampling large sheets. Reopening
        # a framed stream never needs the optional photo runtime.
        if page.width >= 4 and page.height >= 2 and page.crop((0, 0, 4, 2)).tobytes() == TAG.tobytes():
            return super().part(Folio.read(page))
        method, boxes, lines, preview = locations(page)
        if method == "frame":
            return super().part(Folio.read(page))
        stream = Folio(tuple(Glyph.from_image(page.crop(box)) for box in boxes))
        meta = dict(
            kind="image",
            mode=method,
            lines=lines,
            source=sha256(value).hexdigest(),
            size=page.size,
            preview=preview,
            boxes=boxes,
            origins=list(range(len(boxes))),
            turns=0,
            skew=0.0,
        )
        return stream.strip_labels(), meta
