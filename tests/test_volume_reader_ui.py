"""A local server turns the selected page into the ordinary camera input."""

from pathlib import Path
from threading import Thread
from types import SimpleNamespace as S

import pytest
import torch
from PIL import Image

from equisymbol import volume_room as b, open_volume as v
from equisymbol.visual_dialogue import reading, layout
import test_ilm_memory as fixtures
import test_reading_desk

loaded, desk, clocked = fixtures.loaded, fixtures.desk, test_reading_desk.owner


def test_reader_validation():
    tab = S(token="ok", epoch=12)
    for bad in (
        {"tab": "x"},
        {"version": 11},
        {"path": "not an option"},
        {"input": {}, "caption": "x"},
    ):
        with pytest.raises(ValueError):
            b.find(None, tab, dict(tab="ok", version=12) | bad)
    with pytest.raises(ValueError):
        b.Room(S(app=object()), S(app=object()), 0)


@pytest.mark.parametrize("width", [390, 1220])
def test_search_and_paint(desk, clocked, monkeypatch, width):
    web = pytest.importorskip("playwright.sync_api")
    im = Image.new("RGB", (300, 280), "white")
    im.paste("red", (0, 100, 200, 160))
    page = v.png(im)

    def image_input(data):
        if isinstance(data, bytes):
            assert data == page
            return reading.take(layout.Page.take(v.ink.photo(data), ()))
        return reading.take(data)

    monkeypatch.setattr(clocked, "inspect", image_input)

    def choose(q):
        assert q.spelling() == "Which?"
        im2 = q.picture()
        return dict(
            selected=2,
            source="A & B <his>.png",
            documents=4,
            tie=False,
            order=[2, 3, 4, 1],
            scores=[15, 62, 51, 32],
            scale=80,
            matches=[
                dict(
                    question=v.pixels(i, (1, 3), im2.size),
                    page=v.pixels(i, (2, 3), im.size),
                )
                for i in range(3)
            ],
            question=dict(grid=[1, 3], size=im2.size),
            entry=dict(size=im.size),
        ), {"source.png": page, "search.png": v.png(im2)}

    search = S(
        select=choose,
        pages=[S(codes=torch.zeros(4, dtype=torch.uint8))] * 4,
        app=desk.app,
        net=S(W=torch.ones(10)),
    )
    with b.Room(desk, search, port=0) as server:
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with web.sync_playwright() as p:
                if not Path(p.chromium.executable_path).exists():
                    pytest.skip("Browser fixture unavailable")
                browser = p.chromium.launch(headless=True, args=["--disable-gpu"])
                errors = []
                tab = browser.new_page(
                    viewport=dict(width=width, height=930),
                    locale="zh-CN" if width < 500 else "en-US",
                )
                tab.on("pageerror", lambda e: errors.append(str(e)))
                tab.set_default_timeout(7500)
                tab.goto(f"http://127.0.0.1:{server.server_port}/")
                get = tab.locator
                get("#device.ready").wait_for(state="attached")
                assert "4" in get("#lookup").inner_text()
                get("#query").fill("Which?")
                get("#lookup").click()
                get("#lookup:enabled").wait_for()
                assert not errors
                assert not get("#notice").inner_text()
                assert get(".matches").count() == 1
                assert "A & B <his>.png" in get(".matches").inner_text()
                get(".matches").click()
                get(".registration[open]").wait_for()
                assert get(".registration canvas").count() == 2
                get(".matchControls input").press("End")
                assert get(".matchControls output").inner_text() == "3 / 3"
                assert get(".registration").evaluate("d=>d.scrollWidth<=d.clientWidth")
                assert get("body").evaluate("d=>d.scrollWidth<=d.clientWidth")
                tab.keyboard.press("Escape")
                get(".registration").wait_for(state="detached")
                ref = next(iter(server.tabs.values()))[1]
                assert (
                    ref.slot["page"].picture().convert("RGB").tobytes() == im.tobytes()
                )
                assert not errors
                browser.close()
        finally:
            server.shutdown()
            t.join(timeout=15)
            assert not t.is_alive()
