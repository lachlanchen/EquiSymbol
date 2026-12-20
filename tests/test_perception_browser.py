"""Run a whole round trip through the browser and the real camera.

The language backend is a random fixture here. This checks the contract only.
"""

from threading import Thread
from playwright.sync_api import sync_playwright
import pytest
import torch
from equisymbol import reading, stream_room
from equisymbol.visual_dialogue import layout, perception, ink
from radial.read_lines import MODEL

pytest_plugins = ["test_visual_dialogue_session"]


@pytest.mark.skipif(
    not (MODEL / "vision.json").is_file(), reason="Missing optional optical weights"
)
def test_browser_question_to_marks(caller, tmp_path):
    caller.detector = layout.detector()
    caller.about = dict(source="fixture", model="random", device="cpu")
    reader = reading.Reader(caller, camera=perception.Camera())
    original = "Count the apples."
    data = reading.reading.png(ink.snapshot(original))
    src = tmp_path / "scene.png"
    src.write_bytes(data)
    with torch.inference_mode():
        physical = reader.observe(data)
    assert physical.marks.spelling() == original
    assert physical.cuts and physical.cuts != physical.marks
    with stream_room.Room(0, reader) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            with sync_playwright() as pw:
                web = pw.chromium.launch(headless=True, args=["--disable-gpu"])
                try:
                    tab = web.new_page(
                        viewport=dict(width=1024, height=850), accept_downloads=True
                    )
                    errors = []
                    tab.on("pageerror", lambda msg: errors.append(str(msg)))
                    tab.goto(f"http://127.0.0.1:{server.server_port}/?lang=en")
                    tab.locator("#send:enabled").wait_for()
                    tab.locator("#limit").evaluate(
                        "(s)=>{s.add(new Option('2','2'));s.value='2'}"
                    )
                    with tab.expect_file_chooser() as file:
                        tab.click("#addQuestion")
                    file.value.set_files(str(src))
                    tab.wait_for_selector("#questionTag:visible")
                    tab.click("#send")
                    tab.locator(".actions, #error:not(:empty)").first.wait_for(
                        state="attached"
                    )
                    assert not tab.locator("#error").inner_text()
                    tab.get_by_text("Question · Character cuts", exact=True).click()
                    tab.get_by_text(original, exact=True).wait_for()
                    for title, expected in (
                        ("Save original cuts", physical.cuts),
                        ("Save proposed glyphs", physical.marks),
                    ):
                        with tab.expect_download() as loaded:
                            tab.get_by_role("button", name=title).click()
                        path = tmp_path / (title + ".eqg")
                        loaded.value.save_as(path)
                        assert (
                            reading.file_input("--glyphs", str(path)) == expected.glyphs
                        )
                    tab.get_by_role("button", name="Use as question").click()
                    tab.wait_for_selector("#questionTag:visible")
                    tab.click("#send")
                    tab.locator(".turn").nth(1).locator(".strip").wait_for()
                    assert (
                        "Exact glyph readback"
                        in tab.locator(".turn").nth(1).inner_text()
                    )
                    assert not tab.locator("#error").inner_text()
                    assert not errors
                finally:
                    web.close()
        finally:
            server.shutdown()
            worker.join()
