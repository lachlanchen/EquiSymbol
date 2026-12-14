"""Restore the same cut geometry as on the desk. Neither transcripts nor estimated labels travel in the ordered stream."""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace
import sys
from zipfile import ZipFile

import torch
from radial import stream_page_reading as reading
from radial.stream_capture import upright
from radial.stream_vision import image_from
from radial.read_lines import MODEL
from radial.stream_folio import Folio
from radial.stream_selection_base import lexicon
from radial.stream_quote_page import Page
from radial.stream_exchange import loads, dumps
from research import read_stream_paper_questions as base
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

data = base.sources
OUT = data.PUBLIC / "focus"
LOCAL = data.ROOT / "focus"
DOC = OUT / "material.json"
LEDGER = LOCAL / "order.jsonl.gz"
SCRIPT = "research/prepare_stream_cut_pointer.py"
PLAN = OUT / "design.md"
MEASURED = "768a8ca314874b99fec57f46f9e618a6ae63be5711dc4af62dc884944a08bbe1"


def contract(rule):
    if not rule or sha(PLAN) != rule or sha(base.OUT) != MEASURED:
        raise ValueError("Authenticate the proposed conditions and the original cuts")
    pins = [
        PLAN,
        SCRIPT,
        base.SCRIPT,
        base.OUT,
        data.DOC,
        "radial/stream_page_reading.py",
        "radial/stream_flow.py",
        "radial/stream_quote_page.py",
        "radial/read_lines.py",
        "radial/stream_capture.py",
        "radial/stream_vision.py",
        "radial/stream_folio.py",
        "radial/stream_exchange.py",
        "radial/stream_tape.py",
    ]
    return {str(k): sha(k) for k in pins}


def field(joint, archive, info):
    wire = archive.read(info["source"])
    assert data.digest(wire) == info["source"]
    paint = joint.read(loads(wire, joint)).cells
    assert paint.fingerprint == info["source_fp"]
    return paint


def ordered(joint, archive, row):
    field_cells = field(joint, archive, row)
    page = Page.prepare(field_cells, row["positions"])
    assert page.cells.fingerprint == row["fingerprint"]
    return page


def make(joint, model, images, archive, info):
    plane = SimpleNamespace(deskew=info["deskew"], orientation=SimpleNamespace(turns=info["angle"]))
    original = images.read(info["image"])
    assert data.digest(original) == info["image"]
    page = upright(image_from(original), plane).convert("RGBA")
    assert list(page.size) == info["plane"]
    paint = field(joint, archive, info)
    glyphs = []
    for g, (box, method, line, proposed, score), c in zip(
        paint.cells, info["layout"], info["transcript"], strict=True
    ):
        if box is None:
            assert method == "layout" and joint.known(g) == c and c in " \n"
        else:
            assert page.crop(box).tobytes() == g.rgba and proposed == c and method in ("ink", "midpoint")
        glyphs.append(
            replace(
                g,
                box=tuple(box) if box else None,
                method=method,
                line=line,
                suggested=proposed,
                confidence=score,
                text=c if box is None else None,
            )
        )
    view = Folio(tuple(glyphs))
    mapping = reading.resolve(model, view, "learned").mapping
    assert all(view.cells[k].method == "layout" and view.cells[k].box is None for k in mapping.excluded)
    assert tuple(mapping.positions) == tuple(
        reading.layout.read(model, info["transcript"], info["layout"]).apply("learned").positions
    )
    after = Page.prepare(paint, mapping.positions)
    assert after.cells.strip_labels() == view.take(mapping.positions).strip_labels()
    packet = dumps(joint.encode(after.cells))
    assert joint.read(loads(packet, joint)).cells.strip_labels() == after.cells.strip_labels()
    kept = set(mapping.positions)
    assert all(g.box is None or j in kept for j, g in enumerate(glyphs))
    return dict(
        id=info["id"],
        edition=info["edition"],
        image=info["image"],
        source=info["source"],
        source_fp=paint.fingerprint,
        positions=mapping.positions,
        fingerprint=after.cells.fingerprint,
        ordered=data.digest(packet),
        length=len(paint),
        retained=len(after.cells),
        rectangles=sum(g.box is not None for g in glyphs),
    )


def requests(pin):
    if not pin or sha(DOC) != pin:
        raise ValueError("Require authenticated ordering")
    table = read(DOC)
    assert table["bindings"] == contract(sha(PLAN)) and table["layout"] == reading.PIN
    assert sha(base.ROOT / "ink.zip") == read(base.OUT)["files"]["ink.zip"]
    questions = {r["id"]: r for r in data.verified(read(base.OUT)["inputs"])}
    rows = list(load_rows(LEDGER, table["ledger"]))
    assert len(rows) == 344
    assert [(r["id"], r["edition"]) for r in rows] == [
        (i, s) for i in questions for s in data.CONDITIONS
    ]
    return rows, questions


def main(pin):
    t = perf_counter()
    cg = cpu()
    torch.set_num_threads(1)
    if not __debug__ or DOC.exists() or LEDGER.exists():
        raise ValueError("Retain the first measured geometry")
    bindings = contract(pin)
    records = base.verify(MEASURED)
    sources = data.verified(read(base.OUT)["inputs"])
    prompts = {r["id"]: r["questions"] for r in sources}
    model = reading.layout.Model.load(reading.PIN, MODEL / "flow")
    _, joint = lexicon()
    rows = []
    with ZipFile(data.PAGES / "images.zip") as pictures, ZipFile(base.ROOT / "ink.zip") as archive:
        for info in records:
            row = make(joint, model, pictures, archive, info)
            page = ordered(joint, archive, row)
            assert len(page.cells) == row["retained"] and row["id"] in prompts
            rows.append(row)
            if len(rows) % 80 == 0:
                print("pages", len(rows), flush=True)
    assert len(rows) == 344
    totals = {k: sum(r[k] for r in rows) for k in ("retained", "length", "rectangles")}
    assert totals["length"] == 153055 and bindings == contract(pin)
    digest = save_rows(LEDGER, rows)
    report = dict(
        bindings=bindings,
        layout=reading.PIN,
        totals=totals,
        requests=len(rows) * 2,
        images=len(rows),
        ledger=digest,
        cost=receipt(cg, t),
    )
    write(DOC, report)
    print(sha(DOC), totals, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
