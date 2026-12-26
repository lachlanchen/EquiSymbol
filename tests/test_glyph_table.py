"""The live reader should never need the sender's page to undo a layer switch."""

from pathlib import Path
from threading import Thread
import json
import pytest

from equisymbol import glyph_table as gt
from equisymbol.visual_dialogue import reading, layout, ink
from radial.stream_folio import png
import test_reading_table as ui

desk, observed, loaded = ui.desk, ui.observed, ui.loaded


def photo(data):
    if isinstance(data, bytes):
        places = (
            layout.Place((10, 5, 78, 61), 0, 0.8),
            layout.Place((42, 40, 150, 72), 0, 0.7),
        )
        return reading.take(layout.Page.take(ink.photo(data), places))
    return reading.take(data)


def test_clean_payload():
    src = photo(png(ui.page()))
    saved = gt.download(src)
    assert saved["kind"] == "eqg-page"
    assert set(saved["value"]) == {"page.bin", "marks-000.eqg"}
    assert gt.upload(saved) == src
    assert gt.transmit(src)[0] == src
    with pytest.raises(ValueError):
        gt.upload(dict(saved, value={"page.bin": "AA=="}))
    item = reading.take("本")
    assert gt.transmit(item) == (item, None, None)


def test_restore_flow(desk, observed, monkeypatch):
    monkeypatch.setattr(observed, "inspect", ui.camera)
    tab = gt.Tab(desk, None)
    original = ui.camera(png(ui.page()))
    tab.replace("page", original)

    def call(**d):
        return tab.act(dict(tab=tab.token, version=tab.epoch, **d), None)

    call(op="spacing", flow=True)
    tight = tab.slot["page"]
    call(op="layer", view="words")
    assert tab.slot["page"].picture() != tight.picture()
    with pytest.raises(ValueError):
        call(op="spacing", flow=False)
    call(op="layer", view="complete")
    assert tab.slot["page"] == tight
    call(op="spacing", flow=False)
    assert tab.slot["page"] == original
    saved = call(op="save", field="page")["input"]
    call(op="put", field="question", input=saved)
    assert tab.slot["question"] == original
    call(op="clear", field="page")
    assert tab.master is None
    with pytest.raises(ValueError):
        call(op="layer", view="complete")
    tab.close()


@pytest.mark.parametrize("small", [True, False])
def test_browser(desk, observed, monkeypatch, tmp_path, small):
    web = pytest.importorskip("playwright.sync_api")
    monkeypatch.setattr(observed, "inspect", photo)
    source = ui.page()
    payload = png(source)
    with gt.Room(desk, port=0) as room:
        owner = Thread(target=room.serve_forever, daemon=True)
        owner.start()
        try:
            with web.sync_playwright() as factory:
                if not Path(factory.chromium.executable_path).exists():
                    pytest.skip("Requires local Chromium")
                browser = factory.chromium.launch(headless=True, args=["--disable-gpu"])
                tab = browser.new_page(
                    viewport={"width": 390 if small else 1190, "height": 860},
                    locale="zh-CN" if small else "en-US",
                )
                errs = []
                tab.on("pageerror", lambda e: errs.append(str(e)))
                tab.set_default_timeout(8000)
                get = tab.locator
                tab.goto(f"http://127.0.0.1:{room.server_port}/")
                get("#device.ready").wait_for(state="attached")
                assert not get(".ink-views").is_visible()
                get("#file").set_input_files(
                    dict(name="page.png", mimeType="image/png", buffer=payload)
                )
                get(".ink-views summary").click()
                get('#layer-complete[aria-pressed="true"]:enabled').wait_for()
                ref = next(iter(room.tabs.values()))[1]
                original = ref.slot["page"].page
                assert original == gt.glyph_page.scan(payload).layers()
                assert source.tobytes() == original.render().tobytes()
                for mode in ("words", "remainder", "strip", "complete"):
                    get("#layer-" + mode).click()
                    get("#layer-" + mode + '[aria-pressed="true"]:enabled').wait_for()
                    assert ref.orientation == mode and not ref.state()["follow"]
                    if mode != "strip":
                        expected = original.render(
                            "paper" if mode == "remainder" else mode
                        )
                        assert (
                            ref.slot["page"].picture().tobytes() == expected.tobytes()
                        )
                with tab.expect_download() as item:
                    get("#save_source").click()
                file = tmp_path / "source.json"
                item.value.save_as(file)
                d = json.loads(file.read_bytes())
                assert d["kind"] == "eqg-page" and "paper.png" not in str(d)
                get("#detach").click()
                get(".ink-views").wait_for(state="hidden")
                get("#file").set_input_files(str(file))
                get(".ink-views summary").wait_for()
                assert ref.slot["page"].picture().tobytes() == source.tobytes()
                assert not get("#notice").inner_text()
                assert tab.evaluate("document.body.scrollWidth<=innerWidth")
                assert not errs
                browser.close()
        finally:
            room.shutdown()
            owner.join(5)
            assert not owner.is_alive()
