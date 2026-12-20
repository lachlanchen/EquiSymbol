"""Link a real dictionary table to fixture logits only in this interface test."""

from threading import Thread
from pathlib import Path
from hashlib import sha256
import json
import os
from zipfile import ZipFile

import pytest
import torch

from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import (
    reference,
    library,
    network,
    prompt,
    web,
    volume as v,
)
from radial.ilm.tokens import lexicon

pytest_plugins = ["test_visual_dialogue_session"]


@pytest.fixture
def stub(caller, monkeypatch):
    if not v.CATALOGUE.exists():
        pytest.skip("Requires private source library")
    book = v.library()
    head = "牛"
    table, _ = v.table(book, book.lookup(head))
    target = [
        next(i for i, row in enumerate(table.rows, 1) if row.field == word)
        for word in ("oracle", "seal", "Mandarin")
    ]
    codes = caller.proc.tokenizer.encode(head, add_special_tokens=False) + [prompt.END]
    scripted = iter(codes)
    address = iter([*target, 0])

    def fake_title(trunk, x):
        z = x.new_zeros((len(x), 151936))
        z[:, next(scripted)] = 10
        return z

    def fake_row(trunk, codes, x):
        z = x.new_zeros((len(x), 10))
        z[:, next(address)] = 10
        return z

    monkeypatch.setattr(network, "projector", fake_title)
    monkeypatch.setattr(library, "score", fake_row)
    monkeypatch.setattr(
        caller,
        "about",
        dict(model="fixture", source="Local/test-weights", device="cpu", parameters=1),
        raising=False,
    )
    with reference.Reader(
        caller, book, None, dict(arm="untouched", base="fixture")
    ) as reader:
        yield reader, table, target


def test_extract(stub, tmp_path):
    reader, table, goal = stub
    first = reader.model.trunk.language_model.embed_tokens.weight
    with torch.inference_mode():
        item = reader.consult("请给我牛")
        assert item.title.text == "牛" and item.reply.actions == tuple(goal + [0])
        assert first is reader.model.trunk.language_model.embed_tokens.weight
        manifest, files = item.export(reader.about)
        reference.exchange.save(tmp_path / "out", manifest, files)
    marks = Carrier.receive(lexicon(), files["answer.eqg"]).ink
    assert marks.cells == tuple(table.rows[j - 1].ink for j in goal)
    assert [s.ink.digest for s in table.rows] == [
        a["digest"] for a in manifest["entry"]["slots"]
    ]


def test_discuss_picture(stub, monkeypatch):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright
    from equisymbol.visual_dialogue import layout

    reader, table, goal = stub
    monkeypatch.setattr(
        layout,
        "read",
        lambda detector, pic: layout.Page.take(
            pic, [layout.Place((5, 5, 75, 69), 0, 0.5)]
        ),
    )
    with web.Studio(0, reader.model, library=reader) as host:
        thread = Thread(target=host.serve_forever)
        thread.start()
        try:
            with sync_playwright() as pw:
                if not Path(pw.chromium.executable_path).exists():
                    pytest.skip("Requires local Chromium")
                browser = pw.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    page = browser.new_page(viewport=dict(width=1310, height=1020))
                    errors = []
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(f"http://127.0.0.1:{host.server_port}/?lang=zh&sample=ox")
                    page.wait_for_function(
                        "()=>!document.querySelector('#ask').disabled"
                    )
                    assert "牛" in page.locator("#question").input_value()

                    def tap(id):
                        page.locator("#" + id).click()
                        page.wait_for_function(
                            "()=>!document.querySelector('#ask').disabled"
                        )
                        assert page.locator("#error").is_hidden(), page.locator(
                            "#error"
                        ).inner_text()

                    def save(id):
                        with page.expect_download() as dl:
                            tap(id)
                        return Path(dl.value.path())

                    tap("book")
                    assert page.locator("#entryName").inner_text() == "牛"
                    assert page.locator("#rows figure img").count() == 3
                    tap("entryLog summary")
                    with ZipFile(save("getEntry")) as z:
                        data = json.loads(z.read("reply.json"))
                        assert data["answer"]["actions"] == goal + [0]
                        for filename, h in data["files"].items():
                            assert sha256(z.read(filename)).hexdigest() == h
                        assert save("getTitle").read_bytes() == z.read("title.eqg")
                        assert save("getMarks").read_bytes() == z.read("answer.eqg")
                        assert save("getLeaf").read_bytes() == z.read("entry.png")
                    tap("closeBook")
                    tap("recallBook")
                    preview = os.environ.get("BOOK_FIXTURE")
                    for width in (1310, 390):
                        page.set_viewport_size(dict(width=width, height=970))
                        assert page.evaluate(
                            "document.documentElement.scrollWidth<=innerWidth"
                        )
                        if preview:
                            page.screenshot(
                                path=f"{preview}/{width}.png", full_page=True
                            )
                    tap("discuss")
                    assert page.locator("#entryView").is_hidden()
                    assert page.locator("#picture").is_visible()
                    assert (
                        page.locator("#picture").evaluate("el=>el.width")
                        == table.render()[0].width
                    )
                    assert page.locator("#question").input_value() == ""
                    assert not errors
                finally:
                    browser.close()
        finally:
            host.shutdown()
            thread.join()
