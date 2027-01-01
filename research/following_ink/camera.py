"""Collect the same pictures once, independent of the new model and both output laws."""

from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_STORED
import sys
from PIL import Image, ImageDraw
from rapidfuzz.distance import Levenshtein

from radial.stream_folio import Glyph, Folio
from equisymbol.paired_stream import PairedStrip
from equisymbol.ink_translation.reading import Input
from equisymbol.ink_translation import addresses as a
from research.ink_translation import read as old
from research.open_reading import reserve as paper
from tools import read_glyphs as scanner
from . import study as s, reserve
from .study import c

PAGES = "readings.jsonl.gz"
INK = "original.zip"


def unnamed(g):
    face = paper.letters("en")
    box = face.getbbox(g)
    canvas = Image.new(
        "L", (max(1, box[2] - box[0]) + 8, max(1, box[3] - box[1]) + 8), 255
    )
    ImageDraw.Draw(canvas).text((4 - box[0], 4 - box[1]), g, font=face, fill=0)
    return Glyph.from_image(canvas)


def typed(prompt, reference, pipe):
    # Do not give either writer the name of a mark absent from the bank.
    cells = [
        pipe.ink.mark(v - 30) if v < a.LOST else unnamed(ch)
        for ch, v in zip(prompt, reference, strict=True)
    ]
    source = Folio(tuple(cells))
    blob = PairedStrip(source, source).eqr
    view = pipe.inspect(blob)
    assert view.status == "ready" and view.marks == reference
    return blob, dict(
        status=view.status,
        marks=list(view.marks),
        runs=view.runs,
        packet=c.digest(blob),
        edits=0,
        letters=len(reference),
    )


def main(pin):
    site = c.read(c.check(s.earlier.path("site"), old.PAGE))
    t, b = s.begin(
        "camera",
        s.R / "camera.py",
        s.R / "reserve.py",
        s.initial.R / "read.py",
        s.initial.E / "reading.py",
        Path("tools/read_glyphs.py"),
        *(p.relative_to(scanner.ROOT) for p in scanner.ENGINE),
        "equisymbol/open_reading/local.cjs",
        s.earlier.path("site"),
        c.check(Path("docs") / site["spec"]["file"], site["spec"]["sha"]),
        s.initial.path("inputs"),
        c.check(s.path("reservation"), pin),
    )
    source = s.read("reservation", pin)
    pipe = Input(s.inventory())
    keep = set()
    rows = []
    counts = Counter()

    def write(fp):
        with scanner.Reader() as reader, ZipFile(
            fp, "w", compression=ZIP_STORED
        ) as archive, ZipFile(s.file(source, reserve.PHOTOS)) as photos:
            assert reader.model == s.prior("inputs")["camera"] == site["spec"]["sha"]

            def store(key, raw):
                assert c.digest(raw) == key
                if key not in keep:
                    archive.writestr(ZipInfo(key + ".eqr"), raw)
                keep.add(key)

            for i, row in enumerate(s.rows(source, reserve.ROWS)):
                image = photos.read(row["photo"] + ".png")
                assert c.digest(image) == row["photo"]
                item = {
                    k: row[k]
                    for k in (
                        "group",
                        "section",
                        "ordinal",
                        "order",
                        "id",
                        "domain",
                        "photo",
                        "overlap",
                    )
                }
                ref = row["raw"].encode("ascii")
                blob, item["typed"] = typed(row["prompt"], ref, pipe)
                store(c.digest(blob), blob)
                with Image.open(BytesIO(image)) as visual:
                    assert visual.format == "PNG"
                    item["picture"] = old.read(
                        reader, pipe, visual, ref, store, counts, "picture"
                    )
                pred = item["picture"]
                assert pred["edits"] == Levenshtein.distance(ref, bytes(pred["marks"]))
                rows.append(item)
                if i % 80 == 0:
                    print("read", i, dict(counts), flush=True)

    files = {INK: c.install(s.W / INK, write), PAGES: c.rows(s.W / PAGES, rows)}
    assert len(rows) == source["counts"]["sections"]
    s.finish(
        "camera",
        t,
        b,
        files=files,
        reservation=pin,
        previous=s.OLD["inputs"],
        unique_packets=len(keep),
        engine=site["spec"]["sha"],
        observations=len(rows),
        reading=counts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
