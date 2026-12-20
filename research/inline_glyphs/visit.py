"""Private desk walk-through. Keep the larger shelf outside every comparison."""

from __future__ import annotations
from base64 import b64decode
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import sys

import torch

from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import (
    reference,
    runtime,
    library,
    ink,
    exchange,
    columns,
    inline_reading,
)
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from research.visual_dialogue import desk, interact, device, common as c, responses
from . import traces, choose as d, fit, grade

PROTO = d.E / "local.md"
RECEIPT = d.E / "local.json"
FOLDER = d.W / "interactions"
CASES = (
    (
        "water",
        "水",
        "zh",
        "text",
        "水字最早的甲骨文原图是什么样的？请先给我甲骨文原图，然后写出拼音，最后给我篆文原图。",
    ),
    (
        "water-back",
        "水",
        "en",
        "glyphs",
        "For 水, show the original seal script, type the pinyin, then give the original oracle bone script.",
    ),
    (
        "tree",
        "木",
        "zh",
        "image",
        "查木字，先给我甲骨文原图，再写出拼音，最后给我篆文原图。",
    ),
    ("ox", "牛", "zh", "text", None),
    (
        "earth-missing",
        "地",
        "zh",
        "text",
        "地字先给我甲骨文原图，再写拼音，最后给我篆文原图。",
    ),
    ("earth", "地", "zh", "text", "地字先给我金文原图，再写拼音，最后给我篆文原图。"),
    (
        "sea",
        "nautical",
        "en",
        "text",
        "For nautical, type the source language, then show the original picture of the source form.",
    ),
    (
        "sea-back",
        "nautical",
        "en",
        "text",
        "For nautical, show the original picture of the source language, then type the source form.",
    ),
)


def question(tab, key, lang, kind, text):
    tab.visit("interleave" if text is None else "none", lang, phone=key == "ox")
    if text is not None:
        tab.loc("inlineMode").check()
        if kind == "text":
            tab.loc("question").fill(text)
        else:
            if kind == "glyphs":
                payload = Carrier.make(lexicon(), ink.typeset(text)).payload
                ext, mime = "eqg", "application/octet-stream"
            else:
                payload = png(ink.snapshot(text, serif=True, damage=13))
                ext, mime = "png", "image/png"
            tab.store(key + "-input." + ext, payload)
            tab.loc("questionFile").set_input_files(
                dict(name="ask." + ext, mimeType=mime, buffer=payload)
            )
            tab.loc("questionPicture" if kind == "image" else "attached").wait_for(
                state="visible"
            )
            tab.ready()
            return payload
    assert tab.loc("inlineMode").is_checked()
    return tab.loc("question").input_value()


def replay(files, row, raw, visible, table=None):
    names = {c.digest(files[key]) + ".eqg": files[key] for key in (raw, visible)}

    class Store:
        def read(self, name):
            return names[name]

    seen = set()
    ref = dict(record=row, marks=c.digest(files[raw]), packet=c.digest(files[visible]))
    item = (
        responses.replay(Store(), dict(limit=columns.MAX_TITLE, **ref), seen)
        if table is None
        else traces.replay(Store(), seen, ref, table)
    )
    assert len(seen) == len(names)
    return item


def inspect(book, doc, assets, msg, events, query):
    view = events[-1]["consultation"]
    assert events[0]["event"] == "letterhead" and doc["output_mode"] == "mixed"
    assert view["mixed"] and msg["mixed"]
    assert b64decode(view["question"]) == assets["question/image.png"]
    kind = msg["question"]["kind"]
    source = query
    if kind == "glyphs":
        source = Carrier.receive(lexicon(), query).ink
    interact.verify_picture(doc, assets, "question", source)
    title = replay(assets, doc["title"], "title-raw.eqg", "title.eqg")
    assert events[0]["text"] == title.text == view["title"]
    table, status = library.read_page(book, title)
    assert status == doc["status"] == view["status"]
    if table is None:
        assert len(events) == 2 and "answer" not in doc
        return None, None
    page, boxes = table.render()
    assert png(page) == assets["entry.png"] == b64decode(view["page"])
    out = replay(assets, doc["answer"], "answer-raw.eqg", "answer.eqg", table)
    for i, (event, stroke) in enumerate(zip(events[1:-1], out.path, strict=True)):
        assert (
            event["event"] == "inline"
            and event["boundary"] == stroke.boundary
            and event["index"] == i
        )
        if len(stroke.surface):
            assert b64decode(event["ink"]) == exchange.preview(stroke.surface)
        else:
            assert event["ink"] is None
    for img, p, part, segment in zip(
        view["patches"],
        view["segments"],
        doc["segments"],
        inline_reading.runs(out, table),
        strict=True,
    ):
        record, image = segment
        assert record == p and part == dict(**record, file=part["file"])
        assert image == assets[part["file"]] == b64decode(img)
        if p["address"] is not None:
            j = p["address"] - 1
            assert (
                page.crop(boxes[j]).convert("RGBA").tobytes() == table.rows[j].ink.rgba
            )
            assert record["mark"] == table.rows[j].ink.digest
    assert out.valid == view["valid"] and out.stop == view["stop"]
    return table, out


def read(tab, book, key, title, lang, kind, text):
    raw = question(tab, key, lang, kind, text)
    events, elapsed, msg = tab.click("book")
    assert kind == msg["question"]["kind"]
    assert raw == (
        msg["question"]["value"]
        if kind == "text"
        else b64decode(msg["question"]["value"])
    )
    tab.capture(key)
    tab.tap("entryLog summary")
    bundle = tab.fetch("getEntry")
    doc, assets = interact.unpack(bundle)
    digest = tab.store(key + ".zip", bundle)
    assert tab.fetch("getTitle") == assets["title.eqg"]
    table, out = inspect(book, doc, assets, msg, events, raw)
    hit = table is not None and table.title == title
    result = dict(
        name=key,
        kind=kind,
        request=c.digest(raw),
        file=digest,
        wall_s=elapsed,
        status=doc["status"],
        title_matches=hit,
        stop=None,
        fields=[],
        reused=False,
    )
    if out is not None:
        assert tab.fetch("getLeaf") == assets["entry.png"]
        fields = [
            table.rows[q["address"] - 1].field if q["address"] else "typed"
            for q in doc["segments"]
        ]
        result.update(
            stop=out.stop,
            valid=out.valid,
            fields=fields,
            feedback=len(out.feedback),
            marks=len(out.packet.ink),
            answer=c.digest(out.packet.payload),
        )
        if len(out.packet.ink):
            assert tab.fetch("getMarks") == out.packet.payload
            assert tab.fetch("getIllustration") == assets["answer.png"]
            tab.tap("answerSource")
            assert tab.fetch("getPage") == out.packet.payload
            result["reused"] = True
        locate = {s.field: s.reading for s in table.rows}
        if hit:
            # Literal comparisons to the encountered fields only, after downloading the complete free reply.
            result["transcripts"] = [
                [
                    name
                    for name, value in locate.items()
                    if value is not None and value == p["text"]
                ]
                for p in out.parts
                if "text" in p
            ]
            result["oracle_present"] = "oracle" in locate
    return result


def main(plan, pin, edition):
    clock = c.start()
    if RECEIPT.exists() or FOLDER.exists():
        raise FileExistsError(FOLDER)
    result = c.read(grade.RESULT, pin)
    seal = c.read(grade.capture.SEAL, result["freeze"])
    spec = fit.check("split", seal["split"])
    reader = c.read(fit.original.FIT, spec["parent"])
    bindings = {
        **seal["bindings"],
        str(PROTO): plan,
        str(grade.RESULT): pin,
        str(grade.capture.SEAL): result["freeze"],
        **c.pins(
            [
                d.R / "visit.py",
                c.R / "interact.py",
                c.R / "desk.py",
                *(
                    c.M / f
                    for f in (
                        "web.py",
                        "workspace.py",
                        "reference.py",
                        "inline_reading.py",
                        "characters.py",
                        "runtime.py",
                        "exchange.py",
                        "session.py",
                        "layout.py",
                        "studio/index.html",
                        "studio/style.css",
                        "studio/app.js",
                    )
                ),
            ]
        ),
    }
    c.verify(bindings)
    with TemporaryDirectory(dir=d.W) as tmp:
        folder = Path(tmp) / "visits"
        folder.mkdir()
        with runtime.machine("0") as gpu:
            start = perf_counter()
            model = runtime.load("untouched", device=gpu)
            with reference.Reader.open(
                model,
                "adapted",
                expected=reader["weights"],
                characters=edition,
                mixed="split",
                inline_expected=spec["weights"],
            ) as lib:
                loaded = device.tick() - start
                with desk.open_tab(model, folder, lib) as browser:
                    rows = []
                    for case in CASES:
                        rows.append(read(browser, lib.book, *case))
                        print("reading", rows[-1], flush=True)
                    files = browser.files
                    screens = browser.screens
                about = lib.about
            peak = torch.cuda.max_memory_allocated()
            assert peak <= 19 * device.GIB
        assert files == {f.name: c.sha(f) for f in folder.iterdir()}
        c.verify(bindings)
        folder.rename(FOLDER)
    record = dict(
        bindings=bindings,
        examples=rows,
        screens=screens,
        files=files,
        model=model.about,
        reader=about,
        peak=peak,
        loaded_s=loaded,
        cost=c.cost(clock),
        scope="familiar private illustrations, no model selection",
    )
    print("local", c.save(RECEIPT, record), record["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
