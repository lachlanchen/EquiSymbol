"""Recover a local line spacing inside a strongly repeating page layout.

The older camera stays byte-for-byte available. Only the period used for zoning
and ridges can change. Raw carrier cells always bypass this second measurement.
"""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

from PIL import Image
from . import paper
from .language import Tape

HOOK = Path(__file__).resolve().parents[1] / "offline/spacing.js"


def replace(src, old, new):
    if src.count(old) != 1:
        raise ArithmeticError("Unexpected camera version")
    return src.replace(old, new)


@lru_cache(1)
def source():
    """Bind the optional argument in memory. Original call sites remain exact."""
    raw = paper.assets()[0].removesuffix(paper.PROGRAM)
    raw = replace(
        raw,
        'function bands(page, mode = "auto") {',
        'function bands(page, mode = "auto", spacing = null) {',
    )
    raw = replace(
        raw,
        "const { v, wide, high, pitch, strength } = a;",
        """
    if(spacing && a.profile){
        const evidence=LineSpacing.estimate(a);
        Object.assign(spacing,evidence);
        if(evidence.trigger)a.pitch=evidence.adopted;
    }
    const { v, wide, high, pitch, strength } = a;""",
    )
    return HOOK.read_text() + "\n" + raw


COMMAND = """
const data=require('node:fs').readFileSync(0);
const [width,height,k,n,both]=[0,4,8,12,16].map(i=>data.readUInt32LE(i));
if(width*height>5000000||data.length!==20+k+n+4*width*height)throw Error("page");
PocketColumn.load(data.subarray(20,20+k),data.subarray(20+k,20+k+n));
const view=PocketColumn.prepare({width,height,rgba:data.subarray(20+k+n)});
const state={trigger:false};
function read(spacing){
  const layout=PocketColumn.bands(view,'auto',spacing);
  const parts=PocketColumn.locate(view,layout.bands,true);
  return {vertical:layout.v,tilt:layout.tilt,bands:parts.map(p=>[p.phase.boxes,p.rate.boxes])};
}
const measured=read(state);
const previous=both&&state.trigger?read(null):null;
process.stdout.write(JSON.stringify({measured,previous,state}));
"""


@dataclass(frozen=True)
class Analysis:
    layout: paper.Layout
    prior: paper.Layout | None
    spacing: dict


def analyze(page, *, both=False):
    """Return both layouts only for diagnosis. Reuse when spacing hasn't changed."""
    if not paper.size_ok(*page.size) or page.mode != "RGBA":
        raise ValueError("Supply one RGBA photograph")
    w, h = page.size
    small = page
    if w * h > 5000000:
        s = (5000000 / (w * h)) ** 0.5
        small = page.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)
    a, b = small.size
    _, kw, sw = paper.assets()
    wire = struct.pack("<5I", a, b, len(kw), len(sw), int(both)) + kw + sw + small.tobytes()
    try:
        answer = subprocess.run(
            ["node", "-e", source() + COMMAND],
            input=wire,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
            check=True,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
        raise ValueError(
            "The local page filter needs Node 22 and an image within the layout budget"
        ) from e
    rec = json.loads(answer.stdout)
    fingerprint = sha256(page.tobytes()).hexdigest()

    def rect(raw):
        left, t, r, d = raw
        if not (0 <= left < r <= a and 0 <= t < d <= b):
            raise ValueError("Invalid crop")
        return round(w * left / a), round(h * t / b), round(w * r / a), round(h * d / b)

    def decode(record):
        bands = tuple(
            (tuple(map(rect, left)), tuple(map(rect, right))) for left, right in record["bands"]
        )
        if any(sum(len(r[i]) for r in bands) > paper.BOX_LIMIT for i in (0, 1)):
            raise ValueError("Too many crops")
        if (
            sum((r - left) * (d - t) for row in bands for view in row for left, t, r, d in view)
            > 256000000
        ):
            raise ValueError("Page area")
        return paper.Layout(page, (a, b), record["vertical"], record["tilt"], bands, fingerprint)

    layout = decode(rec["measured"])
    previous = decode(rec["previous"]) if rec["previous"] else (layout if both else None)
    return Analysis(layout, previous, rec["state"])


def framed(im):
    return im.width >= 4 and im.height >= 2 and im.crop((0, 0, 4, 2)).tobytes() == paper.TAG.tobytes()


class SpacedInput(paper.BookInput):
    def scan(self, raw):
        im = paper.photo(raw)
        if framed(im):
            raise ValueError("This frame already carries explicit cell boundaries")
        return analyze(im).layout

    def stream(self, *parts):
        def adapt(item):
            if isinstance(item, Image.Image) or (
                isinstance(item, bytes) and not item.startswith((b"<", b"eqglyph\x01"))
            ):
                im = paper.photo(item)
                if framed(im):
                    return paper.Folio.read(im)
                return analyze(im).layout.stream(self.view)
            return item

        ready = tuple(map(adapt, parts))
        if len(ready) == 1 and isinstance(ready[0], Tape):
            return ready[0]
        return super().stream(*ready)
