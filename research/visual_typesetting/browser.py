"""Repeat six character questions on the open edition and retain every reply."""

from pathlib import Path
import sys
from contextlib import contextmanager
import json
from threading import Thread
from playwright.sync_api import sync_playwright
from base64 import b64decode
from equisymbol import type_reader as product
from equisymbol.visual_dialogue import (
    library,
    inline_reading,
    letterpress as lp,
    exchange,
)
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from tempfile import TemporaryDirectory
from time import perf_counter
import torch

from equisymbol import open_inscription as app
from equisymbol.visual_dialogue import open_forms
from research.inline_glyphs import visit
from research.visual_dialogue import common as c, interact
from research.open_inscription import choose as atlas
from . import choose as d


@contextmanager
def open_tab(model, folder, library=None, *, automatic=None):
    with product.Studio(0, model, library=library, automatic=automatic) as server:
        events = []

        class Receipt(product.Handler):
            def send(self, data):
                events.append(
                    json.loads(json.dumps(data, ensure_ascii=False, allow_nan=False))
                )
                super().send(data)

        server.RequestHandlerClass = Receipt
        owner = Thread(target=server.serve_forever)
        owner.start()
        try:
            with sync_playwright() as engine:
                browser = engine.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    tab = interact.Browser(browser, server.server_port, folder, events)
                    yield tab
                    assert not tab.errors, tab.errors
                finally:
                    browser.close()
        finally:
            server.shutdown()
            owner.join()


def public(run, folder, record):
    key = record["name"]
    data = (folder / (key + ".zip")).read_bytes()
    assert c.digest(data) == record["file"]
    doc, files = interact.unpack(data)
    assert doc["reader"]["shelf"] == open_forms.FILES[str(open_forms.CATALOG)]
    assert {k: c.digest(x) for k, x in files.items()} == doc["files"]
    dest = folder / key
    dest.mkdir()
    for k, b in files.items():
        p = Path(k)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("Unexpected member")
        if k in (
            "question/image.png",
            "entry.png",
            "answer.png",
            "answer.eqg",
            "title.png",
        ) or k.startswith("runs/"):
            (dest / p).parent.mkdir(exist_ok=True)
            (dest / p).write_bytes(b)
    record["segments"] = doc.get("segments", [])
    prev = next(r for r in run["examples"] if r["name"] == key)
    assert record["request"] == prev["request"] and record["kind"] == prev["kind"]
    record["same_as_private"] = record.get("answer") is not None and record.get(
        "answer"
    ) == prev.get("answer")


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
    title = visit.replay(assets, doc["title"], "title-raw.eqg", "title.eqg")
    assert events[0]["text"] == title.text == view["title"]
    table, status = library.read_page(book, title)
    assert status == doc["status"] == view["status"]
    if table is None:
        assert len(events) == 2 and "answer" not in doc
        return None, None
    page, boxes = table.render()
    assert png(page) == assets["entry.png"] == b64decode(view["page"])
    assert assets["answer.eqg"] == assets["answer-raw.eqg"]
    row = doc["answer"]
    tray = lp.Tray.print(table)
    pen = lp.Pen(tray)
    for k, (event, (z, g)) in enumerate(zip(events[1:-1], row["scores"], strict=True)):
        address = pen.write(z, g)
        run = pen.runs[-1]
        kind = "word" if pen.actions[-1][1] else ("picture" if address else "stop")
        assert (
            event["index"] == k
            and event["event"] == "inline"
            and event["boundary"] == kind
        )
        if len(run):
            assert b64decode(event["ink"]) == exchange.preview(run)
        else:
            assert event["ink"] is None
    out = product.Return.check(pen.finish(), tray)
    assert out.packet.payload == assets["answer.eqg"]
    assert c.orjson.loads(c.orjson.dumps(out.record())) == row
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
    raw = visit.question(tab, key, lang, kind, text)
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
            feedback=len(out.output.actions),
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


def run(decision, earlier):
    clock = c.start()
    edition = app.EDITION
    c.check(d.E / "result.json", decision)
    assert earlier == "4b8cc0464fbe3d1c28e1294ed83073a1226279c096cd13db087a3e6b31a8028f"
    old = c.read(atlas.E / "mixed.json", earlier)
    prior = old["prior"]
    c.check(app.ROOT / "evidence/stream-v1/visual-dialogue/reader.json", edition)
    parent = c.read(visit.RECEIPT, prior)
    out = d.E / "browser.json"
    pub = d.E / "examples"
    if out.exists() or pub.exists():
        raise FileExistsError(out)
    files = {
        **open_forms.FILES,
        **c.pins(
            [
                d.E / "result.json",
                atlas.E / "mixed.json",
                "equisymbol/type_reader.py",
                "equisymbol/atlas_reader.py",
                c.M / "letterpress.py",
                d.P / "browser.py",
                "equisymbol/open_inscription.py",
                "research/inline_glyphs/visit.py",
                "research/visual_dialogue/desk.py",
                "research/visual_dialogue/interact.py",
                visit.RECEIPT,
                *(
                    c.M / k
                    for k in (
                        "open_forms.py",
                        "inline.py",
                        "inline_reading.py",
                        "reference.py",
                        "web.py",
                        "studio/app.js",
                        "studio/index.html",
                        "studio/style.css",
                    )
                ),
            ]
        ),
    }
    c.verify(files)
    with TemporaryDirectory(dir=d.E) as tmp:
        folder = Path(tmp) / "open"
        folder.mkdir()
        start = perf_counter()
        with product.open_reader("0", decision, experimental=True) as (model, reader):
            loaded = perf_counter() - start
            assert reader.about["inline"]["law"] == "typeset"
            rows = []
            with open_tab(model, folder, reader) as tab:
                for args in visit.CASES[:6]:
                    result = read(tab, reader.book, *args)
                    public(parent, folder, result)
                    assert old["rows"][len(rows)]["request"] == result["request"]
                    print(
                        "illustrations",
                        args[0],
                        result["fields"],
                        result.get("transcripts"),
                        result["stop"],
                        flush=True,
                    )
                    rows.append(result)
                pics = tab.screens
            assert not tab.errors and len(pics) == len(rows) == 6
            peak = torch.cuda.max_memory_allocated()
            assert peak <= 19 * 1024**3
            info = reader.about
        c.verify(files)
        saved = {
            str(f.relative_to(folder)): c.sha(f)
            for f in folder.rglob("*")
            if f.is_file()
        }
        folder.rename(pub)
    record = dict(
        bindings=files,
        edition=edition,
        decision=decision,
        earlier=earlier,
        prior=prior,
        reader=info,
        load_s=loaded,
        peak=peak,
        files=saved,
        screens=pics,
        rows=rows,
        cost=c.cost(clock),
    )
    print("mixed", c.save(out, record), record["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
