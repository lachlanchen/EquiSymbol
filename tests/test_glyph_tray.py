"""Re-enter the originals behind automatic regions, never thumbnails."""

import json
from pathlib import Path
from base64 import b64decode
from threading import Thread
from io import BytesIO
from types import SimpleNamespace
import os

import pytest
from PIL import Image
from equisymbol import glyph_tray as gt, ilm_memory as m
from equisymbol.visual_dialogue import layout
import test_ilm_memory as fixtures

desk, loaded = fixtures.desk, fixtures.loaded
BASE = Path("evidence/stream-v1/reading-edition/samples")
SOURCE = BASE / "water.eqg"


def test_ordered_addresses_and_stale_refusal():
    original = Image.new("RGB", (400, 167), "white")
    original.paste("black", (3, 7, 32, 85))
    original.paste("red", (251, 122, 300, 146))
    boxes = ((0, 0, 81, 142), (165, 5, 400, 151))
    item = m.reading.take(
        layout.Page.take(original, tuple(layout.Place(b, 0, 0.82) for b in boxes))
    )
    tab = SimpleNamespace(
        token="a",
        epoch=11,
        slot={"page": item},
        state=lambda: dict(tab="a", version=11),
    )
    req = dict(tab="a", version=11, source=item.glyphs.fingerprint)
    found = gt.reply(tab, dict(req, op="browse_cells", start=0))
    assert found["count"] == 2
    assert tuple(f["box"] for f in found["cells"]) == boxes
    with Image.open(BytesIO(b64decode(found["cells"][1]["thumb"]))) as th:
        assert th.width <= 174 and th.height <= 94
    r = gt.reply(tab, dict(req, op="assemble", indices=[1, 0, 1]))
    a, b = item.glyphs.cells
    assert m.reading.opaque(b64decode(r["input"]["value"])).cells == (b, a, b)
    assert b.width == 235 and b.height == 146
    assert tab.epoch == 11
    for extra in [
        dict(tab="b"),
        dict(version=10),
        dict(source=""),
        dict(start=True),
        dict(start=3),
    ]:
        with pytest.raises(ValueError):
            gt.reply(tab, dict(req, op="browse_cells", start=0) | extra)
    for indices in (None, 1, [], [True], [3.1], [0] * 65, [-1], [2]):
        with pytest.raises(ValueError):
            gt.select(item, indices)


def test_glyphs_without_character_names():
    packet = m.reading.opaque(SOURCE.read_bytes())
    item = m.reading.take(packet)
    ids = [
        u["cell"]
        for u in json.loads((BASE / "water.json").read_text())["trace"]["answer"][
            "aligned"
        ]
    ]
    assert len(ids) == 2
    desired = ids[::-1] + ids
    assert gt.window(item, 0)["count"] == len(packet)
    result = gt.select(item, desired)
    assert m.reading.opaque(b64decode(result["value"])).cells == tuple(
        packet.cells[j] for j in desired
    )


@pytest.mark.parametrize("width", [390, 1240])
def test_dialogue_input(desk, width, tmp_path):
    web = pytest.importorskip("playwright.sync_api")
    water = m.reading.opaque(SOURCE.read_bytes())
    ids = [
        row["cell"]
        for row in json.loads((BASE / "water.json").read_text())["trace"]["answer"][
            "aligned"
        ]
    ]
    with m.Room(desk, 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with web.sync_playwright() as p:
                if not Path(p.chromium.executable_path).exists():
                    pytest.skip("Browser fixture unavailable")
                browser = p.chromium.launch(headless=True, args=["--disable-gpu"])
                errors = []
                tab = browser.new_page(
                    viewport=dict(width=width, height=934),
                    locale="zh-Hans" if width == 390 else "en-US",
                    accept_downloads=True,
                )
                tab.on("pageerror", lambda e: errors.append(str(e)))
                tab.set_default_timeout(9000)
                tab.goto(f"http://127.0.0.1:{server.server_port}/")
                get = tab.locator
                get("#device.ready").wait_for(state="attached")
                get("#file").set_input_files(str(SOURCE.resolve()))
                get("#open-tray").click()
                get("#tray[open]").wait_for()
                at = 0
                for j in ids:
                    while j >= at + gt.WINDOW:
                        get("#tray-next:enabled").click()
                        at += gt.WINDOW
                    get("#tray-cells button:enabled").nth(j - at).click()
                get("#tray-flip").click()
                get("#tray-cells button:enabled").nth(ids[-1] - at).click()
                assert get("#tray-strip img").count() == 3
                assert get("#tray").evaluate("(d)=>d.scrollWidth<=d.clientWidth")
                assert not errors
                if d := os.environ.get("TRAY_SAMPLE"):
                    tab.screenshot(path=str(Path(d) / f"tray-{width}.png"))
                get("#tray-strip button").nth(2).click()
                with tab.expect_download() as download:
                    get("#tray-eqg").click()
                dst = tmp_path / "selection.eqg"
                download.value.save_as(str(dst))
                want = tuple(water.cells[j] for j in reversed(ids))
                assert m.reading.opaque(dst.read_bytes()).cells == want
                get("#tray-replace:enabled").click()
                get("#tray").wait_for(state="hidden")
                page = next(iter(server.tabs.values()))[1].slot["page"]
                assert page.glyphs.cells == want and page.page is None
                assert not errors
                assert not get("#notice").inner_text()
                browser.close()
        finally:
            server.shutdown()
            thread.join(timeout=10)
            assert not thread.is_alive()
