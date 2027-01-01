"""Read each enrolled source through the public browser camera. No target access."""

from collections import Counter
from io import BytesIO
from pathlib import Path
import sys
import time
from zipfile import ZipFile, ZipInfo, ZIP_STORED

from PIL import Image
from rapidfuzz.distance import Levenshtein

from tools import read_glyphs as scanner
from equisymbol.ink_translation import addresses as a
from equisymbol.ink_translation.reading import Input
from . import study as s, book, reserve as r, locate
from .study import c

STRIPS = "inputs.zip"
PACKETS = "inputs.jsonl.gz"
PANELS = ("typeset", "screen")
VIEWS = ("picture", "typed")
PAGE = "ba92bb001c9d06e0c84abc0c870f9f0de1ce011679b1536e1be199d618d18744"


def source(meta, key):
    return {x: meta[x] for x in ("photo", "domain", "group", "order")} | {"panel": key}


def lineage(pictures):
    roster = s.read("reservation", pictures["reservation"])
    fit = s.read("course", roster["course"])
    register = s.read("book", fit["book"])
    table = c.read(s.file(register, book.FILE))
    return roster, fit, table


def offered(pictures, roster):
    return (
        ("typeset", roster, r.PRINTS, r.ROWS),
        ("screen", pictures, locate.PHOTOS, locate.CASES),
    )


def read(reader, pipe, item, reference, keep, tally, view):
    data = dict(packet=None, duration=None, runs=[], spans=[], marks=[], cuts=None)
    start = time.perf_counter()
    try:
        response = reader.read(item)
    except ValueError as error:
        if view == "typed":
            raise
        data["status"] = "unread"
        data["reason"] = str(error)
    else:
        blob = response.eqr
        reading = pipe.inspect(blob)
        if view == "typed":
            assert reading.status == "ready" and reading.marks == reference
        address = c.digest(blob)
        data.update(
            status=reading.status,
            packet=address,
            marks=list(reading.marks),
            runs=reading.runs,
            spans=reading.spans,
            cuts=response.record["cuts"],
        )
        if view == "picture":
            assert len(data["cuts"]) == len(reading.paired)
        keep(address, blob)
    marks = bytes(data["marks"])
    data["duration"] = time.perf_counter() - start
    data["edits"] = Levenshtein.distance(reference, marks)
    data["letters"] = len(reference)
    tally[data["status"]] += 1
    tally["observations"] += 1
    tally["characters"] += len(reference)
    tally["unidentified"] += marks.count(a.LOST)
    tally["exact"] += int(marks == reference)
    tally["edits"] += data["edits"]
    return data


def process(plan, reader, pipe, archive):
    seen = set()

    def keep(key, raw):
        if key not in seen:
            archive.writestr(ZipInfo(key + ".eqr"), raw)
            seen.add(key)

    stats = {}
    out = []
    for panel, doc, images, cases in plan:
        stats[panel] = {key: Counter() for key in VIEWS}
        with ZipFile(s.file(doc, images)) as photos:
            for i, x in enumerate(s.rows(doc, cases)):
                raw = photos.read(x["photo"] + ".png")
                assert c.digest(raw) == x["photo"]
                ref = x["prompt"].encode("ascii")
                v = source(x, panel)
                with Image.open(BytesIO(raw)) as image:
                    assert image.size == (x["width"], x["height"])
                    for arm in VIEWS:
                        item = image if arm == "picture" else x["prompt"]
                        v[arm] = read(
                            reader, pipe, item, ref, keep, stats[panel][arm], arm
                        )
                out.append(v)
                if i % 50 == 0:
                    print(panel, i, dict(stats[panel]["picture"]), flush=True)
    return out, stats, len(seen)


def main(pin):
    site = c.read(c.check(s.earlier.path("site"), PAGE))
    model = Path("docs") / site["spec"]["file"]
    t, b = s.begin(
        "inputs",
        s.R / "read.py",
        s.R / "book.py",
        s.R / "course.py",
        s.R / "locate.py",
        s.R / "reserve.py",
        s.E / "reading.py",
        Path("tools/read_glyphs.py"),
        *(p.relative_to(scanner.ROOT) for p in scanner.ENGINE),
        "equisymbol/open_reading/local.cjs",
        s.earlier.path("site"),
        c.check(model, site["spec"]["sha"]),
        c.check(s.path("photos"), pin),
    )
    pictures = s.read("photos", pin)
    roster, fit, table = lineage(pictures)
    plan = offered(pictures, roster)
    pipe = Input(table)
    stats = {}
    rows = []
    unique = []

    def body(fp):
        with scanner.Reader() as reader, ZipFile(
            fp, "w", compression=ZIP_STORED
        ) as archive:
            assert site["spec"]["sha"] == reader.model
            entries, count, n = process(plan, reader, pipe, archive)
            rows.extend(entries)
            stats.update(count)
            unique.append(n)

    files = {
        STRIPS: c.install(s.W / STRIPS, body),
        PACKETS: c.rows(s.W / PACKETS, rows),
    }
    assert len(rows) == roster["typeset"]["segments"] + pictures["selected"]["segments"]
    with ZipFile(s.W / STRIPS) as archive:
        assert len(archive.namelist()) == unique[0]
        for x in rows:
            for k in VIEWS:
                v = x[k]
                address = v["packet"]
                if address is None:
                    assert v["status"] == "unread" and k == "picture"
                    continue
                blob = archive.read(address + ".eqr")
                y = pipe.inspect(blob)
                assert (
                    c.digest(blob) == address
                    and y.runs == v["runs"]
                    and list(y.marks) == v["marks"]
                    and y.status == v["status"]
                )
    print(stats, flush=True)
    s.finish(
        "inputs",
        t,
        b,
        photos=pin,
        reservation=pictures["reservation"],
        course=roster["course"],
        book=fit["book"],
        files=files,
        readings=stats,
        condition_count=len(rows) * 2,
        unique_packets=unique[0],
        camera=site["spec"]["sha"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
