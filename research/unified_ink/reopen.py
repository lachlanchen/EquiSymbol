"""Independently reopen all EQR packets, including the photographed observation plane."""

from collections import Counter
from zipfile import ZipFile
import sys

from equisymbol.paired_stream import PairedStrip
from equisymbol.letter_parts.camera import picture
from research.answer_runs import verify
from research.ink_pressure import reserve, study as old
from . import study as s, capture, write
from .study import c


def crops(image, pair, cuts):
    if cuts is None:
        return 0
    assert len(cuts) == len(pair)
    n = 0
    for orig, (x, y, r, b) in zip(pair.original.cells, cuts, strict=True):
        assert 0 <= x < r <= image.width and 0 <= y < b <= image.height
        crop = image.crop((x, y, r, b))
        assert crop.size == (orig.width, orig.height) and crop.tobytes() == orig.rgba
        n += 1
    return n


def check_fields(source):
    population = old.read("population", source["population"])
    items = reserve.inputs(population)
    lookup = {
        (v["mode"], v["i"], v["face"]): v["fields"]
        for v in s.rows(source, capture.SOURCES)
    }
    assert len(lookup) == source["rows"]
    seen = set()
    tally = Counter()
    with ZipFile(s.file(source, capture.FILES)) as z:

        def read(field):
            raw = field["packet"]
            if not raw:
                assert not field["size"]
                tally["missing"] += 1
                return None
            seen.add(raw + ".eqr")
            arr = PairedStrip.loads(capture.get(z, raw))
            assert len(arr) == field["size"]
            tally["fields"] += 1
            return arr

        for item in items:
            for v in lookup.pop(("typed", item["ordinal"], "")).values():
                assert read(v) and v["cuts"] is None
        for item, face, images in reserve.images(population, items):
            for mode in capture.CAMERAS:
                row = lookup.pop((mode, item["ordinal"], face))
                for name, img in zip(capture.NAMES, images, strict=True):
                    field = row[name]
                    pair = read(field)
                    if pair is None:
                        assert mode == "rows"
                        continue
                    if mode == "strokes":
                        assert field["cuts"]
                    if not field["cuts"]:
                        tally["without_boxes"] += 1
                    tally["crops"] += crops(picture(img), pair, field["cuts"])
        assert (
            not lookup and seen == set(z.namelist()) and len(seen) == source["unique"]
        )
    return tally


def main(pin):
    t, b = s.begin(
        "reopen",
        s.R / "reopen.py",
        s.R / "capture.py",
        s.R / "write.py",
        "research/answer_runs/verify.py",
        c.check(s.path("answers"), pin),
    )
    doc = s.read("answers", pin)
    source = s.read("capture", doc["capture"])
    studied = check_fields(source)
    print("recovered", studied, flush=True)
    tables = write.joint()
    assert write.alphabet.manifest(*tables) == doc["alphabet"]
    cases = write.inputs(source, tables)
    seen = set()
    stats = Counter()
    counts = Counter()
    with ZipFile(s.file(doc, write.PACKETS)) as z:

        def read(key):
            seen.add(key + ".eqr")
            return capture.get(z, key)

        for i, (triple, out) in enumerate(
            zip(cases, s.rows(doc, write.ANSWERS), strict=True)
        ):
            rec, x, _ = triple
            assert all(rec[k] == out[k] for k in rec)
            assert all(out[k] == v for k, v in write.prior.fields(x, Counter()).items())
            if not x or not x.within:
                assert out["answer"] is None
                counts["missing"] += 1
            else:
                key = rec["table"]
                main = tables[int(key == "wide")]
                counts[key] += 1
                verify.check(triple, read, out["answer"], "page", main, stats, None)
            if not i % 320:
                print(i, stats["decisions"], flush=True)
        assert stats["sealed"] == sum(q["issued"] for q in doc["calls"].values())
        assert stats["sealed"] + counts["missing"] == doc["inputs"]
        assert (
            stats["citations"] == stats["written"]
            and stats["ink"] == stats["source_cells"]
        )
        assert len(seen) == doc["unique"] and seen == set(z.namelist())
    print("reopened", studied, stats, counts, flush=True)
    s.finish(
        "reopen",
        t,
        b,
        answers=pin,
        capture=doc["capture"],
        sections=counts,
        cells=studied,
        answers_checked=stats,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
