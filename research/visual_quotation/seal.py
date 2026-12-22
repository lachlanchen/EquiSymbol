"""Verify every question, response packet, source crop and intervention before scoring."""

from collections import Counter
from functools import lru_cache
from zipfile import ZipFile
import math
import sys
from equisymbol.visual_dialogue import ink, reading, volume
from radial.stream_folio import Glyph, png
from . import study as s, emit, panel
from .study import c


def unpack(archive, files, used):
    if set(files) != {"answer.png", "answer.eqg"}:
        raise ValueError("Required both forms of the answer")
    data = {k: archive.read(v) for k, v in files.items()}
    assert {k: c.digest(v) for k, v in data.items()} == files
    (value,) = reading.opaque(data["answer.eqg"]).cells
    assert value == value.anonymous() and png(value.original()) == data["answer.png"]
    used.update(files.values())
    return value


def check_answer(answer, table, load):
    if table is None:
        assert answer == dict(stop="no_page")
        return False
    im, boxes = table.render()
    assert answer["page"] == ink.visual_hash(im)
    if answer["stop"] == "layout":
        assert emit.reader.printed(im) is None
        return False
    assert answer["stop"] == "complete" and answer["title"] == table.title
    logits = answer["scores"]
    assert len(logits) == len(boxes) and all(map(math.isfinite, logits))
    j = logits.index(max(logits))
    assert j == answer["position"] and list(boxes[j]) == answer["box"]
    actual = load(answer["files"])
    assert actual == Glyph.from_image(im.crop(boxes[j])) == table.rows[j].ink
    assert actual.digest == answer["ink"]
    return True


def check_code(answer, table, marks):
    code = answer["probe"]
    book = emit.reader.Sheet.print(table)
    blocks = 0
    n = 0
    for i, ((pic, slots), (frame, out)) in enumerate(
        zip(emit.binary_pages(book, marks), code["bits"], strict=True)
    ):
        assert len(slots) == len(table.rows) and ink.visual_hash(pic) == frame
        assert out == slots[answer["position"]].digest
        n += int(out == marks[1].digest) << i
        blocks += 1
    assert n == answer["position"] == code["recovered"]
    assert blocks == (len(table.rows) - 1).bit_length()
    assert code["shifted"] == table.rows[(n + 1) % len(table.rows)].ink.digest
    return blocks


def pointers(rows):
    items = {(r["cohort"], r["rank"], r["index"], r["view"]): r for r in rows}
    if len(items) != len(rows):
        raise ValueError("Repeated lookup")
    return items


def provenance(src, previous):
    for cohort, entries in src.items():
        for i, row in enumerate(entries):
            for view in emit.old.PRESENTATIONS:
                for j, q in enumerate(row["questions"]):
                    k = cohort, row["rank"], j, view
                    known = (
                        previous[k[1:]]["evidence"] if cohort == "original" else None
                    )
                    yield k, i, row, panel.pictured(q, view), known


def verify(info, src):
    inputs, previous = emit.access(src)
    items = pointers(list(c.consume(emit.OUTPUT, info["files"]["answers"])))
    used = set()
    seen = set()
    marks = emit.bits()
    totals = Counter()
    with volume.library() as book, ZipFile(
        c.check(emit.ARCHIVE, info["files"]["pixels"])
    ) as archive:

        @lru_cache(maxsize=96)
        def lookup(title):
            return emit.reader.table_for(book, title)

        @lru_cache(maxsize=128)
        def read(first, last):
            return unpack(archive, {"answer.png": first, "answer.eqg": last}, used)

        def load(files):
            assert set(files) == {"answer.png", "answer.eqg"}
            return read(files["answer.png"], files["answer.eqg"])

        for k, i, row, img, known in provenance(inputs, previous):
            assert k not in seen
            seen.add(k)
            x = items[k]
            assert (
                x["ordinal"] == i
                and x["pool"] == row["pool"]
                and x["question"] == ink.visual_hash(img)
            )
            assert set(x["openings"]) == {"interval", "individual"}
            table = lookup(row["title"])
            assert (
                table is not None and ink.visual_hash(table.render()[0]) == row["sheet"]
            )
            sources = {mode: lookup(z["title"]) for mode, z in x["openings"].items()}
            if known is not None:
                sources["matched"] = (
                    lookup(known.get("title")) if known["status"] == "opened" else None
                )
                assert x["question"] == known["question"]
            sources.update(given=table, rotated=table.rotated(), other=table)
            assert sources.keys() == x["arms"].keys()
            for name, page in sources.items():
                returned = x["arms"][name]
                totals["decisions"] += 1
                if check_answer(returned, page, load):
                    totals["strips"] += 1
                    if name == "given":
                        totals["bits"] += check_code(returned, page, marks)
                        totals["codes"] += 1
            other = items[k[0], k[1], 1 - k[2], k[3]]["arms"]["given"]
            assert x["arms"]["other"] == {
                a: v for a, v in other.items() if a != "probe"
            }
        assert (
            set(archive.namelist()) == used
            and len(used) == len(archive.namelist()) == info["archive_entries"]
        )
    assert len(seen) == len(items) == info["questions"] == 1024
    assert totals["decisions"] == info["responses"] == 5632
    return totals


def main(pin):
    t = s.start("seal")
    info, b = s.read("emit", pin)
    src, part = s.read("panel", info["panel"])
    assert part.items() <= b.items()
    total = verify(info, src)
    b |= s.bind(s.R / "seal.py")
    s.end(
        "seal",
        t,
        b,
        emit=pin,
        panel=info["panel"],
        files=info["files"],
        questions=info["questions"],
        checks=total,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
