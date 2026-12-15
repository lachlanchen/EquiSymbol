"""Local line evidence for dense pages. One camera for named and unencoded glyphs.

The measurements live in JavaScript so Python and a browser can use the
same decision on the same preview. All emitted pixels come from the input.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import struct
import json
import subprocess
from PIL import Image
from . import spacing, paper
from .language import Tape

HOOK = Path(__file__).resolve().parents[1] / "offline/texture.js"


@lru_cache(1)
def source():
    """Extend only the call that nominates lines. Retain the earlier path."""
    body = spacing.source()
    body = spacing.replace(
        body,
        'function bands(page, mode = "auto", spacing = null) {',
        'function bands(page, mode = "auto", spacing = null, texture = null) {',
    )
    body = spacing.replace(
        body,
        'const a = (mode === "auto" ? takeV : mode === "vertical") ? ver : hor;',
        'let a = (mode === "auto" ? takeV : mode === "vertical") ? ver : hor;',
    )
    loc = "const { v, wide, high, pitch, strength } = a;"
    body = spacing.replace(
        body, loc, "if (texture) a=LineTexture.decide(page,a,hor,ver,texture);\n" + loc
    )
    return HOOK.read_text() + "\n" + body


COMMAND = r"""
const data=require('node:fs').readFileSync(0);
const [width,height,k,n,only,w,h]=[0,4,8,12,16,20,24].map(i=>data.readUInt32LE(i));
if(width*height>5000000||data.length!==28+k+n+4*width*height)throw Error("preview");
PocketColumn.load(data.subarray(28,28+k),data.subarray(28+k,28+k+n));
const view=PocketColumn.prepare({width,height,rgba:data.subarray(28+k+n)});
const prior={}, diagnosis={changed:false,unreliable:false,test:null,old:null,fallback:false};
let layout=PocketColumn.bands(view,"auto",prior,diagnosis);
function read(layout){
 const parts=PocketColumn.locate(view,layout.bands,true);
 return {vertical:layout.v,tilt:layout.tilt,bands:parts.map(p=>[p.phase.boxes,p.rate.boxes])};
}
let result=null;
try {
 if(diagnosis.changed||!only)result=read(layout);
} catch(e){
 if(!diagnosis.changed||!/Page has too many ink columns|Page too long|Too many crops/.test(e.message))throw e;
 diagnosis.changed=false;
 diagnosis.fallback=true;
 diagnosis.reason=e.message;
 if(!only)result=read(PocketColumn.bands(view,"auto",{}));
}
process.stdout.write(JSON.stringify({diagnosis,prior,result}));
"""


@dataclass(frozen=True)
class View:
    layout: paper.Layout | None
    decision: dict
    spacing: dict


def preview(im: Image.Image):
    if not paper.size_ok(*im.size) or im.mode != "RGBA":
        raise ValueError("Supply one RGBA photograph")
    w, h = im.size
    if w * h <= 5000000:
        return im
    f = (5000000 / (w * h)) ** 0.5
    return im.resize((max(1, int(w * f)), max(1, int(h * f))), Image.Resampling.LANCZOS)


def decode(im, small, raw):
    a, b = small.size
    w, h = im.size

    def corner(box):
        lft, t, r, d = box
        if not (0 <= lft < r <= a and 0 <= t < d <= b):
            raise ValueError("Invalid crop")
        return round(w * lft / a), round(h * t / b), round(w * r / a), round(h * d / b)

    pairs = tuple((tuple(map(corner, phase)), tuple(map(corner, rate))) for phase, rate in raw["bands"])
    if any(sum(len(row[i]) for row in pairs) > paper.BOX_LIMIT for i in range(2)):
        raise OverflowError("Too many crops")
    if sum((r - x) * (b - y) for row in pairs for side in row for x, y, r, b in side) > 256_000_000:
        raise OverflowError("Page area")
    return paper.Layout(
        im, (a, b), raw["vertical"], raw["tilt"], pairs, sha256(im.tobytes()).hexdigest()
    )


def analyze(im: Image.Image, *, only_changed=False):
    """Measure one page. only_changed permits reuse of a verified prior array."""
    small = preview(im)
    _, kernel, state = paper.assets()
    wire = (
        struct.pack("<7I", *small.size, len(kernel), len(state), int(only_changed), *im.size)
        + kernel
        + state
        + small.tobytes()
    )
    try:
        payload = subprocess.run(
            ["node", "-e", source() + COMMAND],
            input=wire,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
            check=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise ValueError("The page filter needs Node 22 and a valid preview") from e
    item = json.loads(payload)
    status = item["diagnosis"]
    try:
        layout = None if item["result"] is None else decode(im, small, item["result"])
    except OverflowError as e:
        if not status["changed"]:
            raise ValueError(str(e)) from e
        status.update(changed=False, fallback=True, reason=str(e))
        layout = None if only_changed else spacing.analyze(im).layout
    if layout is None and (not only_changed or status["changed"]):
        raise ValueError("Missing page layout")
    return View(layout, status, item["prior"])


class DenseInput(paper.BookInput):
    """Replace a page input without changing the reader or its evidence addresses."""

    def inspect(self, raw):
        im = paper.photo(raw)
        if spacing.framed(im):
            raise ValueError("This frame already carries explicit cell boundaries")
        return analyze(im)

    def scan(self, raw):
        return self.inspect(raw).layout

    def stream(self, *parts):
        def adapt(v):
            if isinstance(v, Image.Image) or (
                isinstance(v, bytes) and not v.startswith((b"<", b"eqglyph\x01"))
            ):
                im = paper.photo(v)
                if spacing.framed(im):
                    return paper.Folio.read(im)
                return analyze(im).layout.stream(self.view)
            return v

        items = tuple(map(adapt, parts))
        if len(items) == 1 and isinstance(items[0], Tape):
            return items[0]
        return super().stream(*items)
