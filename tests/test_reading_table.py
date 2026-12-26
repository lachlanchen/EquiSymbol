"""Exercise reversible spacing, isolation and combined search controls."""

from pathlib import Path
from threading import Thread
from types import SimpleNamespace as S

import pytest
import torch
from PIL import Image

from equisymbol import reading_table as app
from equisymbol.visual_dialogue import ink, reading, layout
import test_ilm_memory as fixtures
import test_reading_desk

loaded, desk, observed = fixtures.loaded, fixtures.desk, test_reading_desk.owner


def page():
    im = Image.new("RGB", (230, 140), "white")
    for x in range(0, 202, 25):
        for y in range(10, 120, 26):
            im.paste("red", (x, y, x + 14, y + 13))
    im.putpixel((201, 120), (254, 255, 255))
    return im


def camera(data):
    if isinstance(data, bytes):
        return reading.take(layout.Page.take(ink.photo(data), ()))
    return reading.take(data)


def test_verify_rebuilt():
    before = camera(app.png(page()))
    spaced, route = app.show(S(inspect=camera), before)
    assert spaced.picture().width < page().width
    assert route.recover(spaced.picture()).tobytes() == page().tobytes()
    with pytest.raises(ValueError):
        app.show(S(inspect=lambda _: before), before)
    with pytest.raises(ValueError):
        app.show(S(), None)


def test_one_step_restore(desk, observed, monkeypatch):
    monkeypatch.setattr(observed, "inspect", camera)
    a = app.Tab(desk, None)
    p = camera(app.png(page()))
    a.replace("page", p)

    def call(**kw):
        return a.act(
            dict(tab=a.token, op="spacing", version=a.epoch, flow=True) | kw, None
        )

    for args in (
        dict(tab="x"),
        dict(version=a.epoch - 1),
        dict(flow=1),
        dict(page=1),
        dict(flow=False),
        dict(version=True),
    ):
        with pytest.raises(ValueError):
            call(**args)
    assert a.slot["page"] is p
    assert call()["view"]["spacing"]["reversible"]
    with pytest.raises(ValueError):
        call()
    call(flow=False)
    assert a.slot["page"] is p
    call()
    a.replace("page", p)
    with pytest.raises(ValueError):
        call(flow=False)
    a.close()
    assert not a.slot and a.history_view is None


@pytest.mark.parametrize("book", [True, False])
def test_reader_controls(desk, observed, monkeypatch, book):
    web = pytest.importorskip("playwright.sync_api")
    pixels = app.png(page())
    monkeypatch.setattr(observed, "inspect", camera)

    def choose(q):
        im = q.picture()
        return dict(
            selected=1,
            documents=1,
            source="leaf",
            tie=False,
            question=dict(grid=[1, 1], size=list(im.size)),
            entry=dict(size=list(page().size)),
            order=[1],
            scores=[38],
            scale=55,
            matches=[],
        ), {"source.png": pixels, "search.png": app.png(im)}

    search = (
        S(
            select=choose,
            pages=[S(codes=torch.zeros(4, dtype=torch.uint8))],
            app=desk.app,
            net=S(W=torch.ones(9)),
        )
        if book
        else None
    )
    with app.Room(desk, search, port=0) as room:
        t = Thread(target=room.serve_forever, daemon=True)
        t.start()
        try:
            with web.sync_playwright() as p:
                if not Path(p.chromium.executable_path).exists():
                    pytest.skip("Browser fixture unavailable")
                browser = p.chromium.launch(headless=True, args=["--disable-gpu"])
                errors = []
                ui = browser.new_page(
                    viewport=dict(width=1190 if book else 390, height=890),
                    locale="en-US" if book else "zh-CN",
                )
                get = ui.locator
                ui.on("pageerror", lambda e: errors.append(str(e)))
                ui.set_default_timeout(6000)
                ui.goto(f"http://127.0.0.1:{room.server_port}/")
                get("#device.ready").wait_for(state="attached")
                assert not get("#respace").is_visible()
                assert get("#lookup").count() == int(book)
                if book:
                    get("#query").fill("Which?")
                    get("#lookup").click()
                    get(".matches").wait_for()
                else:
                    get("#file").set_input_files(
                        dict(name="ink.png", mimeType="image/png", buffer=pixels)
                    )
                get("#respace:enabled").wait_for()
                ref = next(iter(room.tabs.values()))[1]
                original = ref.slot["page"]
                assert original.picture().tobytes() == page().tobytes()
                get("#respace").click()
                get('#respace[aria-pressed="true"]:enabled').wait_for()
                assert ref.history_view and not ref.state()["follow"]
                assert ref.slot["page"].picture().width < page().width
                assert not get("#notice").inner_text()
                assert get("body").evaluate("d=>d.scrollWidth<=d.clientWidth")
                get("#respace").click()
                get('#respace[aria-pressed="false"]:enabled').wait_for()
                assert ref.slot["page"] is original
                assert not errors
                browser.close()
        finally:
            room.shutdown()


@pytest.mark.parametrize("field", ["page", "question"])
def test_chosen_layout(desk, observed, monkeypatch, field):
    from base64 import b64encode

    monkeypatch.setattr(observed, "inspect", camera)
    model = app.page_rhythm.Model((0.0,) * 40, (1.0,) * 40, (0.0,) * 40, 1.0)
    a = app.Tab(desk, None, detector=model)
    put = dict(
        op="put",
        tab=a.token,
        version=a.epoch,
        field=field,
        input=dict(kind="image", value=b64encode(app.png(page())).decode()),
    )
    result = a.act(put, None)
    assert (
        result["view"]["layout"]["positive"] and result["view"]["spacing"]["reversible"]
    )
    assert a.slot[field].picture().tobytes() != page().tobytes()
    with pytest.raises(ValueError):
        a.act(put, None)
    undo = dict(tab=a.token, version=a.epoch)
    if field == "page":
        undo.update(op="spacing", flow=False)
    else:
        undo.update(op="original_question")
    a.act(undo, None)
    assert a.slot[field].picture().tobytes() == page().tobytes()
    assert not a.layouts
    with pytest.raises(ValueError):
        a.act(undo, None)
    a.close()
