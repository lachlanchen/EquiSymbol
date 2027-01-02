"""Use the trained script choice on every full page. No oracle regions."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile
import cv2
import torch

from equisymbol.visual_dialogue import ink_slots
from equisymbol.marked_paragraphs import page
from equisymbol.letter_parts import desk, camera
from equisymbol.unified_ink import optics
from equisymbol.mixed_quotes import script
from equisymbol.mixed_quotes.choice import Weight
from equisymbol.paired_stream import PairedStrip
from equisymbol.studio_ink.typeset import literal
from research.marked_paragraphs import capture
from . import study as s, course, print_pages, fit
from .study import c

CODE = [
    *fit.observe.CODE,
    s.R / "fit.py",
    s.R / "read.py",
    c.check(
        s.A / "observation.md",
        "d83e37a5e658da85f1c05f3287820f30cd03ba39107010f007e5f517814dee4f",
    ),
    s.M / "letter_parts/desk.py",
    s.M / "letter_parts/release.py",
    s.M / "unified_ink/optics.py",
    s.M / "stream_camera.py",
]
PAGES = "read.zip"
DATA = "read.gz"


def inspect(z, view, raw, eye, devices):
    photo = camera.picture(raw)
    name, value = script.select(eye, photo)
    reader = devices[name]
    candidates = ink_slots.locate(page.detector(), photo)
    item = dict(
        photo=view["photo"],
        route=name,
        logit=value,
        proposed=[x.box for x in candidates],
        questions=[capture.save(z, literal(q).eqr) for q in view["asks"]],
    )
    try:
        seen = page.recognize(photo, candidates, reader.sensor, reader.model)
    except ValueError as error:
        if not isinstance(error, camera.Unreadable) and str(error) not in (
            "No readable line",
            "Use fewer text lines",
            "Expected one to 4096 located marks",
        ):
            raise
        return dict(item, status="camera", reason=str(error), positions=[], boxes=[])
    tape = seen.stream
    raw = tape.eqr
    assert PairedStrip.loads(raw) == tape
    camera.witness(photo, tape, seen.cuts)
    loc = list(seen.entries)
    boxes = [capture.block(seen.cuts[j], tape.original.cells[j]) for j in loc]
    assert [tuple(a["rect"]) for a in boxes] == [tuple(t) for t in item["proposed"]]
    return dict(
        item,
        status="read",
        positions=loc,
        boxes=boxes,
        page=capture.save(z, raw),
        cuts=seen.cuts,
        glyphs=len(tape),
        eye=seen.camera,
        rgba=seen.rgba,
    )


def main(pin):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    t, b = s.begin("read", *CODE, c.check(s.path("fit"), pin))
    fit_ = s.read("fit", pin)
    teach = s.read("teach", fit_["teach"])
    original = s.read("print", fit_["source"])
    pages = list(s.rows(original, print_pages.HELD))
    assert len(pages) == 676 and all(
        set(p) == {"index", "printing", "photo", "asks"} for p in pages
    )
    started = perf_counter()
    eye = Weight.load(s.file(teach, course.EYE), teach["files"][course.EYE])
    devices = dict(latin=desk.sensor(), zh=optics.sensor())
    page.detector()
    load = perf_counter() - started
    rows = []

    def write(f):
        with ZipFile(f, "w") as z, ZipFile(
            s.file(original, print_pages.DRAW)
        ) as archive:
            assert len(archive.namelist()) == len(pages)
            for i, view in enumerate(pages):
                raw = print_pages.compose.get(archive, view["photo"])
                begin = perf_counter()
                result = inspect(z, view, raw, eye, devices)
                rows.append(dict(result, seconds=perf_counter() - begin))
                if (i + 1) % 80 == 0:
                    print(
                        "pages",
                        len(rows),
                        round(perf_counter() - started, 2),
                        flush=True,
                    )

    files = {PAGES: c.install(s.W / PAGES, write), DATA: c.rows(s.W / DATA, rows)}
    assert len(rows) == len(pages)
    s.finish(
        "read",
        t,
        b,
        files=files,
        fit=pin,
        source=fit_["source"],
        teach=fit_["teach"],
        load=load,
        eyes=Counter(v["route"] for v in rows),
        status=Counter(v["status"] for v in rows),
        boxes=Counter(str(len(v["boxes"])) for v in rows),
        total=len(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
