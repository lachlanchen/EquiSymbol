"""Render entire fields. The location ledger stays out of inference."""

from collections import Counter
from io import BytesIO
from math import ceil
import sys
from unicodedata import bidirectional, category
from zipfile import ZipFile
from PIL import Image, ImageFont, ImageDraw
from equisymbol.letter_parts import alphabet as a
from . import reserve as r, study as s
from .study import c

WIDTH = 1016
PT = 28
PITCH = 46
PAD = 24
PIXELS = "print.zip"
ROSTER = "photos.gz"
CENTRES = "locations.gz"
FIELDS = ("p", "q")


def rows(text, face, width=WIDTH):
    if not text or a.tidy(text) != text:
        raise ValueError("Print normalized fields")
    lines = []
    line = ""
    for run in text.split(" "):
        proposed = f"{line} {run}" if line else run
        if line and face.getlength(proposed, direction="ltr") > width:
            lines.append(line)
            line = run
        else:
            line = proposed
    lines.append(line)
    if " ".join(lines) != text:
        raise ValueError("Lost word at line break")
    return lines


def visual_positions(line):
    # For the few inline right-to-left spans, carry logical indices through
    # the bidi pass. Orientation of the surrounding paragraph stays horizontal.
    if all(bidirectional(x) not in ("R", "AL") for x in line):
        return range(len(line))
    from bidi import algorithm as bidi

    v = bidi.get_empty_storage()
    v["base_level"] = 0
    v["base_dir"] = "L"
    bidi.get_embedding_levels(line, v)
    for i, item in enumerate(v["chars"]):
        item["index"] = i
    bidi.explicit_embed_and_overrides(v)
    for fn in (
        bidi.resolve_weak_types,
        bidi.resolve_neutral_types,
        bidi.resolve_implicit_levels,
        bidi.reorder_resolved_levels,
    ):
        fn(v, False)
    return [x["index"] for x in v["chars"]]


def positions(face, line, x, y):
    edges = [0] + [
        face.getlength(line[: i + 1], direction="ltr") for i in range(len(line))
    ]
    delta = [b - a for a, b in zip(edges, edges[1:])]
    places = [None] * len(line)
    for i in visual_positions(line):
        w = delta[i]
        if not line[i].isspace() and category(line[i]) != "Cf" and w > 0:
            places[i] = (x + w / 2, y - face.size / 3)
        x += w
    return places


def print_field(text, face, width=WIDTH):
    lines = rows(text, face, width)
    longest = max(face.getlength(x, direction="ltr") for x in lines)
    canvas = Image.new("L", (ceil(longest) + 2 * PAD, len(lines) * PITCH + PAD), 255)
    draw = ImageDraw.Draw(canvas)
    centres = []
    for i, line in enumerate(lines):
        y = i * PITCH + 42
        draw.text((PAD, y), line, fill=0, anchor="ls", font=face, direction="ltr")
        if i:
            centres.append(None)
        centres.extend(positions(face, line, PAD, y))
    if len(centres) != len(text):
        raise ValueError("Lost location")
    bbox = canvas.point(lambda v: 255 - v).getbbox()
    if bbox and (
        min(bbox[:2]) < 2 or bbox[2] + 2 > canvas.width or bbox[3] + 2 > canvas.height
    ):
        raise ValueError("Ink reached the edge of the photograph")
    if any(
        p and not (0 <= p[0] < canvas.width and 0 <= p[1] < canvas.height)
        for p in centres
    ):
        raise ValueError("Impossible location")
    out = BytesIO()
    canvas.save(out, format="PNG", compress_level=3)
    return out.getvalue(), centres, len(lines)


def contents(z, digest, ext):
    data = z.read(digest + "." + ext)
    if c.digest(data) != digest:
        raise ValueError("Image or stream does not match ledger")
    return data


def push(z, seen, raw, ext):
    key = c.digest(raw)
    if key not in seen:
        z.writestr(key + "." + ext, raw)
        seen.add(key)
    return key


def main(pin):
    t, b = s.begin(
        "print",
        s.R / "print_pages.py",
        s.R / "reserve.py",
        s.path("population"),
        s.A / "printing.md",
        *r.FACES.values(),
    )
    population = s.read("population", pin)
    assert population["qualified"]
    requests = list(s.rows(population, r.PAGES))
    fonts = {k: ImageFont.truetype(str(p), PT) for k, p in r.FACES.items()}
    counts = Counter()
    records = []
    seen = set()
    geometry = []

    def build(f):
        with ZipFile(f, "w") as z:
            for doc in requests:
                common = {k: doc[k] for k in ("rank", "lang")}
                for kind, face in fonts.items():
                    request = dict(**common, face=kind)
                    here = {}
                    for fld in FIELDS:
                        text = doc[fld]
                        raw, loc, n = print_field(text, face)
                        key = push(z, seen, raw, "png")
                        request[fld] = key
                        here[fld] = loc
                        counts["letters"] += len(text)
                        counts["spaces"] += text.count(" ")
                        counts["centres"] += sum(pos is not None for pos in loc)
                        counts["lines"] += n
                    records.append(request)
                    geometry.append(dict(**request, centres=here))
                if len(records) % 128 == 0:
                    print("printed", len(records), len(seen), flush=True)

    files = {
        PIXELS: c.install(s.W / PIXELS, build),
        ROSTER: c.rows(s.W / ROSTER, records),
        CENTRES: c.rows(s.W / CENTRES, geometry),
    }
    counts["unlocated"] = counts["letters"] - counts["centres"] - counts["spaces"]
    assert len(records) == 2 * population["passages"] and counts["letters"] == 2 * sum(
        v["counts"]["chars"] for v in population["counts"].values()
    )
    with ZipFile(s.W / PIXELS) as z:
        assert len(z.namelist()) == len(seen)
        for key in sorted(seen):
            with Image.open(BytesIO(contents(z, key, "png"))) as img:
                img.load()
                assert img.mode == "L" and not img.info
    s.finish(
        "print",
        t,
        b,
        files=files,
        population=pin,
        views=len(records),
        sheets=len(seen),
        counts=dict(counts),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
