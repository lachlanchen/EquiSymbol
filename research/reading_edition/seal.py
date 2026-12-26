"""Close 64 complete scan histories and four fixture pages before grading."""

from collections import Counter
from zipfile import ZipFile
import sys

from radial.stream_folio import png
from research.scan_alphabet import seal as old
from research.glyph_citations import seal as papers
from equisymbol.visual_dialogue import ink, reading_edition as e, reading_windows
from . import study as s, write
from .study import choose, c


def same(a, b):
    if old.serial(a) != old.serial(b):
        raise ValueError("The archived presentation differs from its source")


def material():
    src = c.read(choose.OUT, s.SOURCE)
    for row, photo in choose.pictures(src):
        yield row["png"], photo.convert("RGB"), s.pair(row["ordinal"])
    for path, questions in s.shipping():
        yield c.sha(path), ink.photo(path.read_bytes()), questions


def restore(page, row, name, spec):
    leaf = old.reconstruct(page, row["camera"], "spelling")
    if name in s.VIEWS:
        sheet = e.printed_column(leaf, name) if leaf.status == "ready" else None
    elif leaf.status == "ready":
        sheet = e.printed_column(leaf)
    else:
        if spec["kind"] not in ("drawings", "whole", "layout"):
            raise ValueError("Unrecognized route")
        if spec["kind"] == "drawings":
            bounds = [v for part in spec["entries"] for v in part["addresses"]]
            bounds.sort(key=lambda a: a["first"])
            # Recover the exact final rectangles without re-detecting.
            slots = []
            for part in spec["entries"]:

                def check_slot(address):
                    tile = reading_windows.original(page, tuple(address["box"]))
                    assert tile.digest == part["digest"]
                    return tile

                tiles = [check_slot(v) for v in part["addresses"]]
                assert tiles and all(tile == tiles[0] for tile in tiles)
                slots.append(
                    e.volume.Slot(
                        "source", part["label"], tiles[0], tuple(part["addresses"])
                    )
                )
            table = e.volume.Table("Page", tuple(slots))
            reg = reading_windows.Register(table, page, "drawings", spec["count"], ())
            info = {k: v for k, v in spec.items() if k not in ("title", "entries")}
            assert bounds[0]["first"] == 0 and bounds[-1]["after"] == spec["count"]
            assert all(a["after"] == b["first"] for a, b in zip(bounds, bounds[1:]))
            sheet = e.Sheet(reg, table, info)
        else:
            r = reading_windows.make(page, [tuple(b) for b in row["bounds"]], "layout")
            sheet = e.Sheet(
                r,
                r.table,
                dict(
                    kind=r.method,
                    camera="no_camera",
                    count=r.count,
                    scale_denominator=reading_windows.cost((0, 0, 1, 1)),
                    scales=[a.need for a in r.regions],
                ),
            )
    same(None if sheet is None else sheet.describe(), spec)
    return sheet


def verify(info):
    rows = list(c.consume(s.W / "answers.jsonl.gz", info["outputs"]))
    assert len(rows) == 68
    seen = set()
    counts = Counter()
    with ZipFile(c.check(s.W / "packets.zip", info["packets"])) as z:
        for i, ((h, page, questions), r) in enumerate(
            zip(material(), rows, strict=True)
        ):
            assert r["index"] == i and r["source"] == h
            assert r["submitted"] == c.digest(png(page))
            assert all(
                0 <= a < x <= page.width and 0 <= b < y <= page.height
                for a, b, x, y in r["bounds"]
            )
            same(r["geometry"], write.geometric([tuple(b) for b in r["bounds"]]))
            assert set(r["views"]) == (set(s.VIEWS) if i < 64 else {"automatic"})
            for name, entry in r["views"].items():
                sheet = restore(page, r, name, entry["sheet"])
                for q, turn in zip(questions, entry["turns"], strict=True):
                    counts["requests"] += 1
                    counts[turn["status"]] += 1
                    assert turn["request"] == c.digest(q)
                    if sheet is None:
                        assert turn == dict(status="unavailable", request=c.digest(q))
                        continue
                    assert turn["photo"] == ink.visual_hash(e.reading.take(q).picture())
                    obj = papers.decode(z, seen, turn, sheet)
                    assert turn["aligned"] == e.verify(sheet, obj)
                    proof, boxes = e.printed(obj.mixed.packet)
                    same(boxes, turn["boxes"])
                    assert (
                        c.digest(proof) == turn["proof"] and turn["status"] == "written"
                    )
                    counts["decisions"] += len(obj.inputs)
                    counts["pictures"] += len(obj.citations)
                    counts["caps"] += obj.mixed.stop == "cap"
        assert set(z.namelist()) == {h + ".eqg" for h in seen}
        assert len(seen) == info["unique_packets"] == len(z.namelist())
    assert counts == info["counts"]
    return rows


def main(pin):
    start = s.begin("sealed")
    rec = s.read("write", pin)
    bound = rec["bindings"] | s.bind(
        s.path("write"),
        s.R / "seal.py",
        "research/glyph_citations/seal.py",
        "research/scan_alphabet/seal.py",
    )
    verify(rec)
    s.publish(
        "sealed",
        start,
        bound,
        write=pin,
        counts=rec["counts"],
        pages=68,
        authenticated=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
