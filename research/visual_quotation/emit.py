"""Record every heading, answer strip and intervention before joining either answer file."""

from dataclasses import asdict
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import time
from functools import lru_cache
import torch
import cv2
from PIL import Image, ImageDraw

from equisymbol.visual_dialogue import (
    visual_quotation as reader,
    ink,
    glance,
    volume,
    reading,
)
from radial.stream_folio import Glyph, png
from research.consultation import read as earlier, choose as old
from research.visual_evidence_selection import collect as glances
from . import fit, panel, study as s
from .study import c

OPENED = "d491df30d6fb4231021ba0d22da18e2510eecda0e288d720241f9414f397944e"
ARCHIVE = s.W / "returns.zip"
OUTPUT = s.W / "responses.jsonl.gz"
NOW = time.perf_counter_ns


def state(pin):
    doc, b = s.read("fit", pin)
    src, part = s.read("panel", doc["panel"])
    assert (
        part.items() <= b.items() and doc["steps"] == fit.STEPS and not doc["discarded"]
    )
    alphabet = c.read(c.BASE / "visual-focus/alphabet.json", s.ABC)
    selector = c.read(c.BASE / "visual-evidence-selection/fit.json", s.GLANCE)
    files = {
        str(fit.OUT): doc["weights"],
        str(s.SHAPES): alphabet["shapes"],
        str(s.SELECTOR): selector["weights"],
    }
    b |= files | s.bind(
        s.R / "emit.py",
        s.R / "panel.py",
        c.M / "glance.py",
        c.M / "spot_ink.py",
        c.M / "visual_quotation.py",
        c.M / "reading.py",
        c.M / "fovea.py",
        c.M / "volume.py",
        "equisymbol/visible_reply.py",
        old.R / "read.py",
        glances.R / "collect.py",
    )
    c.verify(files)
    return doc, src, b


def restore(b):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return reader.Reader.load(
        subject=(fit.OUT, b[str(fit.OUT)]),
        alphabet=(s.SHAPES, b[str(s.SHAPES)]),
        selector=(s.SELECTOR, b[str(s.SELECTOR)]),
    )


def access(src):
    previous = old.source(s.OLD)
    recent = panel.requests(src)
    assert (
        panel.summary(previous) == src["earlier"]
        and panel.summary(recent) == src["cases"]
    )
    opening = earlier.closed(earlier.OPEN, OPENED)
    assert opening["source"] == s.OLD
    return {"original": previous, "further": recent}, glances.delivered(
        previous, opening
    )


def pack_index(assets, slot):
    key = slot.ink.digest
    if key not in assets.known:
        payload = reader.visible(slot.ink)
        data = {}
        for part, raw in payload.items():
            k = c.digest(raw)
            if k not in assets.added:
                assets.file.writestr(k, raw, compress_type=ZIP_DEFLATED)
                assets.added.add(k)
            data[part] = k
        assets.known[key] = data
    return assets.known[key]


class Archive:
    def __init__(self, file):
        self.known = {}
        self.added = set()
        self.file = file


def bits():
    marks = []
    for j in range(2):
        tile = Image.new("RGB", (41, 31), "white")
        d = ImageDraw.Draw(tile)
        d.arc(
            (2, 2, 38, 26), start=15 + 90 * j, end=264 + 90 * j, fill="black", width=3
        )
        d.line((5, 6 + j * 18, 35, 23 - j * 17), fill="#0A6585", width=4)
        marks.append(Glyph.from_image(tile))
    return tuple(marks)


def binary_pages(sheet, marks):
    rules = glance.detect(sheet.picture)
    if rules is None or len(rules.bands) != len(sheet.channel):
        raise ValueError("No visible rules")
    for shift in range((len(sheet.channel) - 1).bit_length()):
        pic = sheet.picture.copy()
        channel = []
        for i, (top, end) in enumerate(rules.bands):
            mark = marks[(i >> shift) & 1]
            left, upper = 490, (top + end - mark.height) // 2
            pic.paste("white", (484, top, pic.width, end - 1))
            pic.paste(mark.original().convert("RGB"), (left, upper))
            channel.append(
                Glyph.from_image(
                    pic.crop((left, upper, left + mark.width, upper + mark.height))
                )
            )
        assert (
            glance.detect(pic) == rules
            and pic.crop((0, 0, 484, pic.height)).tobytes()
            == sheet.picture.crop((0, 0, 484, pic.height)).tobytes()
        )
        yield pic, tuple(channel)


def test_return(model, question, sheet, choice, marks):
    idx = choice.address
    if idx is None:
        return None
    moved = sheet.channel[1:] + sheet.channel[:1]
    actual = choice.emit(moved)
    checks = []
    code = 0
    for k, (new, values) in enumerate(binary_pages(sheet, marks)):
        decision = reader.find(model.selector, question, new)
        if decision != choice:
            raise ValueError("Replacing payloads changed the choice")
        bit = decision.emit(values)
        code |= marks.index(bit) << k
        checks.append([ink.visual_hash(new), bit.digest])
    if code != idx or actual != sheet.channel[(idx + 1) % len(moved)]:
        raise ValueError("Address inconsistent under replacement")
    return dict(bits=checks, recovered=code, shifted=actual.digest)


def turn(model, question, table, assets, *, verify=None):
    if table is None:
        return dict(stop="no_page")
    sheet = reader.Sheet.print(table)
    pic = ink.visual_hash(sheet.picture)
    decision = reader.find(model.selector, question, sheet.picture)
    i = decision.address
    if i is None:
        return dict(stop="layout", page=pic)
    mark = decision.emit(sheet.channel)
    assert mark == table.rows[i].ink and table.receive(mark) == i + 1
    rec = dict(
        stop="complete",
        page=pic,
        position=i,
        scores=list(decision.scores),
        title=table.title,
        box=sheet.boxes[i],
        ink=mark.digest,
        files=pack_index(assets, table.rows[i]),
    )
    if verify is not None:
        rec["probe"] = test_return(model, question, sheet, decision, verify)
    return rec


def authentic(z, original, question, row, view, j, lookup):
    op = original[row["rank"], j, view]
    p = earlier.restore(z, op["question"]).picture()
    ev = op["evidence"]
    assert ink.visual_hash(p) == ev["question"] == ink.visual_hash(question)
    if ev["status"] != "opened":
        assert "sheet" not in ev
        return None
    full = earlier.restore(z, {k: ev["files"]["entry/" + k] for k in reading.PAGE})
    table = lookup(ev["title"])
    assert (
        ink.visual_hash(full.picture())
        == ev["sheet"]
        == ink.visual_hash(table.render()[0])
    )
    return table


def run(model, book, inputs, original, archives, assets):
    @lru_cache(maxsize=24)
    def lookup(name):
        return reader.table_for(book, name)

    marks = bits()
    for cohort, rows in inputs.items():
        for i, row in enumerate(rows):
            table = lookup(row["title"])
            assert table and ink.visual_hash(table.render()[0]) == row["sheet"]
            ordered = table.rotated()
            for view in old.PRESENTATIONS:
                pics = [panel.pictured(q, view) for q in row["questions"]]
                for j, img in enumerate(pics):
                    t = NOW()
                    detected = model.locate(img)
                    locate_ns = NOW() - t
                    titles = {k: asdict(m) for k, m in detected.items()}
                    # Complete the unaided paths before any control with a supplied page.
                    arms = {
                        k: turn(model, img, lookup(m.title), assets)
                        for k, m in detected.items()
                    }
                    if cohort == "original":
                        native = authentic(
                            archives, original, img, row, view, j, lookup
                        )
                        arms["matched"] = turn(model, img, native, assets)
                    arms["given"] = turn(model, img, table, assets, verify=marks)
                    arms["other"] = turn(model, pics[1 - j], table, assets)
                    arms["rotated"] = turn(model, img, ordered, assets)
                    yield dict(
                        cohort=cohort,
                        rank=row["rank"],
                        pool=row["pool"],
                        index=j,
                        view=view,
                        ordinal=i,
                        question=ink.visual_hash(img),
                        openings=titles,
                        locate_ns=locate_ns,
                        arms=arms,
                    )
            if (i + 1) % 16 == 0:
                print(cohort, i + 1, flush=True)


def main(pin):
    t = s.start("emit")
    doc, src, b = state(pin)
    if not src["qualified"]:
        raise ValueError("Empty cohort")
    inputs, prev = access(src)
    b[str(earlier.OPEN)] = OPENED
    initial = NOW()
    m = restore(b)
    load_ns = NOW() - initial
    dims = m.dimensions()
    assert dims["parameters"] < 21_000_000
    with volume.library() as book, ZipFile(old.W / "openings/assets.zip") as z, ZipFile(
        ARCHIVE, "x"
    ) as f:
        records = Archive(f)
        rows = list(run(m, book, inputs, prev, z, records))
    assert len(rows) == 1024
    files = dict(answers=c.rows(OUTPUT, rows), pixels=c.sha(ARCHIVE))
    s.end(
        "emit",
        t,
        b,
        fit=pin,
        panel=doc["panel"],
        dimensions=dims,
        load_ns=load_ns,
        questions=len(rows),
        responses=sum(len(r["arms"]) for r in rows),
        unique_glyphs=len(records.known),
        files=files,
        archive_entries=len(records.added),
        probes=[c.digest(png(k.original())) for k in bits()],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
