"""Test sight lines, transfer and state isolation using artificial shapes and scores."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from zipfile import ZipFile
import pytest
import torch

from equisymbol.visual_dialogue import plates, layout, web, reference, workspace
from radial.stream_routing import orient
from test_scan_alphabet import fixture, s, small

from test_inline_glyphs import drive

caller = small.caller


@pytest.fixture
def scene(caller, monkeypatch):
    f = fixture()

    def read(payload):
        image = s.ink.photo(payload)
        if image.size != f.plane.size:
            assert image.size == f.plane.size[::-1]
            return replace(f, turns=1)
        if image.getpixel((1, 1)) == (0, 0, 0):
            return replace(f, plane=image, items=(), status="no_plate")
        return f

    monkeypatch.setattr(
        plates, "camera", lambda: SimpleNamespace(read=read, parameters=0)
    )
    monkeypatch.setattr(plates, "available", lambda x: x is not None)
    monkeypatch.setattr(layout, "read", lambda net, image: layout.Page.take(image, []))
    monkeypatch.setattr(
        caller,
        "about",
        dict(model="fixture", source="test", device="cpu", parameters=1),
        raising=False,
    )
    update = (
        s.network.Update(caller.trunk, blocks=1, rank=4).eval().requires_grad_(False)
    )
    writer = (
        s.inline.Writer(caller.trunk, "split", blocks=1, rank=4)
        .eval()
        .requires_grad_(False)
    )
    keys = writer.ids
    emit = iter(
        [
            *s.inline.surface.partner().joint.alphabet.encode("篆书"),
            keys.pictures[1],
            s.inline.prompt.END,
        ]
    )
    monkeypatch.setattr(
        writer, "readout", lambda *a: torch.as_tensor(drive(next(emit))).unsqueeze(0)
    )
    select = iter([2, 1, 0])

    def scores(trunk, codes, hidden):
        values = hidden.new_zeros((len(hidden), 10))
        values[:, next(select)] = 10
        return values

    monkeypatch.setattr(s.library, "score", scores)
    info = dict(
        arm="adapted",
        base="fixture",
        weights="fixture",
        inline=dict(weights="fixture", law="split"),
    )
    # No database or lookup capability.
    return f, reference.Reader(caller, None, update, info, writer)


def test_display_mapping(scene):
    f, reader = scene
    for n in range(4):
        for it in f.items:
            box = plates.unturn(it.original.box, f.plane.size, n)
            crop = orient(f.plane, (4 - n) % 4).crop(box)
            assert orient(crop, n).convert("RGBA").tobytes() == it.original.rgba
    app = workspace.Workspace(reader.model, library=reader)
    try:
        app.load(s.png(orient(f.plane, 3)))
        args = dict(
            revision=0,
            op="scan",
            question=dict(kind="text", value="请摘图"),
            mixed=False,
        )
        got = app.process(args, lambda r: None)["consultation"]
        assert got["actions"] == (2, 1, 0) and got["turns"] == 1
        assert (
            len(got["source_boxes"]) == 3 and got["source"] == app.session.source.hash
        )
        with pytest.raises(ValueError):
            app.file("title")
        packet = s.Carrier.receive(s.lexicon(), app.file("marks")[1])
        assert packet.ink.cells == tuple(
            f.items[j].original.anonymous() for j in (1, 0)
        )
        bad = f.plane.copy()
        bad.putpixel((1, 1), (0, 0, 0))
        app.load(s.png(bad))
        answer = app.process(dict(args, revision=1), lambda r: None)["consultation"]
        assert answer["status"] == "no_plate" and not answer.get("patches")
        with pytest.raises(ValueError):
            app.file("marks")
        app.process(dict(op="reset", revision=2), lambda r: None)
        with pytest.raises(ValueError):
            app.process(dict(args, revision=3), lambda r: None)
    finally:
        app.close()


def test_uploaded_column(scene):
    browser = pytest.importorskip("playwright.sync_api")
    f, reader = scene
    with web.Studio(
        0, reader.model, library=reader
    ) as app, browser.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip("Requires local Chromium")
        worker = Thread(target=app.serve_forever)
        worker.start()
        try:
            chrome = pw.chromium.launch(
                headless=True, args=["--disable-gpu", "--disable-background-networking"]
            )
            try:
                page = chrome.new_page(viewport={"width": 1320, "height": 950})
                page.set_default_timeout(18000)
                errors = []
                page.on("pageerror", lambda x: errors.append(str(x)))
                page.goto(f"http://127.0.0.1:{app.server_port}/?lang=zh")

                def settled():
                    page.wait_for_function(
                        "()=>!document.querySelector('#ask').disabled"
                    )
                    assert page.locator("#error").is_hidden(), page.locator(
                        "#error"
                    ).inner_text()

                settled()
                assert page.locator("#scan").is_hidden()
                page.locator("#pageFile").set_input_files(
                    dict(
                        name="drawing.png", mimeType="image/png", buffer=s.png(f.plane)
                    )
                )
                page.locator("#scan").wait_for()
                settled()
                page.locator("#question").fill("图和题签")
                page.locator("#inlineMode").check()
                page.locator("#scan").click()
                settled()
                assert (
                    page.locator("#rows figure").count() == 2
                    and page.locator("#entryName").inner_text() == "原页摘图"
                )
                assert page.locator("#rows .typedRun").count() == 1
                target = page.locator("#rows figure[tabindex]")
                target.focus()
                assert page.evaluate("()=>traced") == list(f.items[1].original.box)
                page.locator("#entryLog summary").click()
                assert page.locator("#getTitle").is_hidden()
                with page.expect_download() as dl:
                    page.locator("#getEntry").click()
                with ZipFile(dl.value.path()) as z:
                    data = json.loads(z.read("reply.json"))
                    assert data["lookup"] is False
                    assert data["runs"][0]["text"] == "篆书"
                    assert data["runs"][1]["address"] == 2
                    assert z.read("quoted/1.png") == s.png(
                        f.items[1].original.original()
                    )
                    for k, h in data["files"].items():
                        assert sha256(z.read(k)).hexdigest() == h
                settled()
                page.locator("#answerSource").click()
                settled()
                assert page.locator("#scan").is_hidden() and page.evaluate(
                    "()=>traced===null"
                )
                assert not errors
            finally:
                chrome.close()
        finally:
            app.shutdown()
            worker.join()


def test_private_ui_driver(scene, tmp_path):
    from research.scan_alphabet import browser
    from research.visual_dialogue import desk

    f, reader = scene
    emitted = s.Carrier.make(
        s.lexicon(),
        s.Folio((f.items[1].original.anonymous(), f.items[0].original.anonymous())),
    )
    history = dict(
        camera=json.loads(json.dumps(f.evidence())),
        board=s.ink.visual_hash(f.arrange().render()[0]),
        outputs=[
            dict(record=dict(stop="stop"), packet=sha256(emitted.payload).hexdigest()),
            dict(record=dict(stop="close"), packet=sha256(emitted.payload).hexdigest()),
        ],
    )
    q = s.Carrier.make(s.lexicon(), s.ink.typeset("取原图").strip_labels())
    browser_api = pytest.importorskip("playwright.sync_api")
    with browser_api.sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip("Requires Chromium")
    with desk.open_tab(reader.model, tmp_path, reader) as tab:
        for i, k in enumerate((False, True)):
            info = browser.visit(tab, str(i), s.png(f.plane), q.payload, k, history, i)
            assert info["same_packet"] != k and info["same_stop"]
            assert info["reused"] and info["quoted"] == 2 - i
