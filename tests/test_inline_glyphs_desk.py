"""Exercise the real interface with a scripted path confined to this test module."""

from pathlib import Path
from threading import Thread
from zipfile import ZipFile
import json
import os
import pytest
import torch
from test_inline_glyphs import drive
from equisymbol.visual_dialogue import inline as m, web, reference
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import png

import test_visual_library_desk as desk
import test_visual_dialogue_session as model

# Explicit aliases also work when the original modules were already collected.
book_stub = desk.stub
caller = model.caller


@pytest.fixture
def inline_desk(book_stub, monkeypatch):
    reader, table, (a, b, _) = book_stub
    ids = m.ports()
    writer = (
        m.Writer(reader.model.trunk, "split", blocks=1, rank=4)
        .eval()
        .requires_grad_(False)
    )
    typed = "niú 1 · 牛"
    codes = m.surface.partner().joint.alphabet.encode(typed)
    seq = [ids.pictures[a - 1], *codes, ids.pictures[b - 1], m.prompt.END]
    supply = iter(seq)

    def next_test_action(trunk, h, n):
        return torch.as_tensor(drive(next(supply))).unsqueeze(0)

    monkeypatch.setattr(writer, "readout", next_test_action)
    reader.writer = writer
    reader.about["inline"] = dict(weights="fixture", law="split")
    return reader, table, seq, typed, a, b


def test_stream_export(inline_desk):
    reader, table, seq, typed, a, b = inline_desk
    events = []
    item = reader.consult("牛", mixed=True, mark_event=lambda i, j, s: events.append(s))
    assert tuple(events) == item.reply.path and item.reply.feedback == tuple(seq)
    assert not reader.writer.update.in_use
    record, files = item.export(reader.about)
    assert record["segments"][1]["text"] == typed
    assert [p["address"] for p in record["segments"]] == [a, None, b]
    assert files["runs/1.png"] == png(table.rows[a - 1].ink.original())
    assert files["runs/3.png"] == png(table.rows[b - 1].ink.original())
    for name, surface in (
        ("answer", item.reply.packet.ink),
        ("answer-raw", item.reply.raw),
    ):
        assert (
            Carrier.receive(lexicon(), files[name + ".eqg"]).ink.fingerprint
            == surface.fingerprint
        )


def test_missing_writer(book_stub):
    reader, _, _ = book_stub
    with pytest.raises(ValueError, match="no mixed"):
        reader.consult("牛", mixed=True)
    with pytest.raises(ValueError, match="trained page"):
        reference.Reader.open(reader.model, "untouched", mixed="flat")


def test_browser_reuse(inline_desk):
    pw = pytest.importorskip("playwright.sync_api")
    reader, table, seq, typed, a, b = inline_desk
    with web.Studio(0, reader.model, library=reader) as host, pw.sync_playwright() as p:
        if not Path(p.chromium.executable_path).exists():
            pytest.skip("Requires Chromium")
        worker = Thread(target=host.serve_forever)
        worker.start()
        try:
            browser = p.chromium.launch(
                headless=True, args=["--disable-gpu", "--disable-background-networking"]
            )
            try:
                page = browser.new_page(viewport={"width": 1300, "height": 1000})
                page.set_default_timeout(12000)
                errors = []
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.goto(
                    f"http://127.0.0.1:{host.server_port}/?lang=zh&sample=interleave"
                )
                page.wait_for_function(
                    "()=>document.querySelector('#inlineMode').checked"
                )

                def tap(key):
                    page.locator("#" + key).click()
                    page.wait_for_function(
                        "()=>!document.querySelector('#ask').disabled"
                    )
                    assert not page.locator("#error").is_visible(), page.locator(
                        "#error"
                    ).text_content()

                def download(key):
                    with page.expect_download() as dl:
                        tap(key)
                    return dl.value.path()

                assert "牛" in page.locator("#question").input_value()
                tap("book")
                assert page.locator("#rows figure").count() == 3
                assert page.locator("#rows .typedRun").count() == 1
                assert typed in page.locator("#provenance").text_content()
                for width in (1300, 390):
                    page.set_viewport_size(dict(width=width, height=913))
                    assert page.evaluate(
                        "document.documentElement.scrollWidth<=innerWidth"
                    )
                    if os.environ.get("INLINE_FIXTURE"):
                        page.screenshot(
                            path=os.environ["INLINE_FIXTURE"] + f"/{width}.png",
                            full_page=True,
                        )
                page.locator("#entryLog summary").click()
                with ZipFile(download("getEntry")) as z:
                    record = json.loads(z.read("reply.json"))
                    assert record["answer"]["feedback"] == seq
                    assert record["segments"][1]["text"] == typed
                    out = z.read("answer.eqg")
                    assert download("getMarks").read_bytes() == out
                    assert download("getIllustration").read_bytes() == z.read(
                        "answer.png"
                    )
                tap("answerSource")
                assert page.locator("#entryView").is_hidden()
                assert not errors
                packet = Carrier.receive(lexicon(), out)
                ws = list(host.sessions.values())[0][1]
                assert ws.source().supplied.fingerprint == packet.ink.fingerprint
            finally:
                browser.close()
        finally:
            host.shutdown()
            worker.join()


@pytest.mark.parametrize("k", [1, 2, 3])
def test_delivered_receipt(inline_desk, k, monkeypatch, tmp_path):
    from research.visual_dialogue import desk as browser
    from research.inline_glyphs import visit
    from equisymbol.visual_dialogue import layout

    reader, table, seq, typed, a, b = inline_desk
    monkeypatch.setattr(
        layout,
        "read",
        lambda detector, pic: layout.Page.take(
            pic, [layout.Place((10, 10, 50, 50), 0, 0.7)]
        ),
    )
    case = visit.CASES[k]
    with browser.open_tab(reader.model, tmp_path, reader) as tab:
        r = visit.read(tab, reader.book, *case)
        assert r["reused"] and r["valid"] and r["title_matches"] == (case[1] == "牛")
        assert r["fields"] == ["oracle", "typed", "seal"]
