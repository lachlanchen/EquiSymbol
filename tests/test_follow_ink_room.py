"""Exercise the local browser with a tiny random transformer and real glyph data."""

from threading import Thread
from hashlib import sha256
from pathlib import Path
import pytest
from playwright.sync_api import sync_playwright
from test_follow_ink_learning import tiny
from equisymbol import page_room, reading, stream_room
from equisymbol.visual_dialogue import (
    print_page,
    page_path,
    lookback,
    session,
    workspace,
)


def test_walk(monkeypatch, tmp_path):
    from research.printed_questions.prepare import processor

    if not Path(".local/multimodal/base/tokenizer.json").is_file():
        pytest.skip("Needs the public tokenizer")
    trunk = tiny()
    base = session.Model(processor(), trunk, None)
    base.about = dict(
        source="tiny",
        model="fixture",
        device="cpu",
        parameters=0,
        components={},
        edition="public",
    )
    owner = page_path.Model(
        base,
        lookback.Update(trunk).eval().requires_grad_(False),
        label="follow",
        pin="fixture",
    )
    reader = reading.Reader(owner, camera=print_page.Camera())
    ordinary = stream_room.Chat.write

    def short(self, msg, send):
        return ordinary(self, dict(msg, limit=3), send)

    monkeypatch.setattr(stream_room.Chat, "write", short)
    with page_room.Room(0, reader) as srv:
        thread = Thread(target=srv.serve_forever)
        thread.start()
        try:
            with sync_playwright() as api:
                web = api.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    tab = web.new_page(
                        viewport={"width": 1020, "height": 860}, accept_downloads=True
                    )
                    errors = []
                    tab.on("pageerror", lambda err: errors.append(str(err)))
                    tab.set_default_timeout(15000)
                    tab.goto(f"http://127.0.0.1:{srv.server_port}/?lang=en")
                    tab.locator("#send:enabled").wait_for()
                    tab.click("#typePage")
                    tab.fill(
                        "#pageText",
                        "Wheat left the port on Friday. Coffee arrived on Monday.",
                    )
                    tab.click("#usePageText")
                    tab.fill("#question", "When did coffee arrive?")
                    tab.click("#send")
                    tab.locator("#send:enabled").wait_for()
                    assert tab.locator("#error").inner_text() == ""
                    panel = tab.locator(".sight-trail")
                    panel.wait_for()
                    panel.locator("canvas[width][height]").wait_for()
                    key = next(iter(srv.tabs))
                    chat = srv.tabs[key][1]
                    trace = chat.stream.trail
                    assert tab.evaluate("state.answer.trail.digest") == trace.digest
                    assert (
                        tab.evaluate("state.answer.trail.rgb")
                        == chat.stream.source.hash
                    )
                    if len(trace.weights) > 1:
                        panel.get_by_role(
                            "button", name="Next step", exact=True
                        ).click()
                    step = int(panel.locator("input").input_value())
                    crop = trace.cut(chat.stream.source.picture, step)
                    with tab.expect_download() as file:
                        panel.get_by_text("Save region · EQG", exact=True).click()
                    assert (
                        sha256(file.value.path().read_bytes()).digest()
                        == sha256(crop.assets()["glyphs.eqg"]).digest()
                    )
                    tab.locator("#send:enabled").wait_for()
                    panel.get_by_text("Use region as page", exact=True).click()
                    tab.locator("#send:enabled").wait_for()
                    assert (
                        workspace.decoded(tab.evaluate("source.value"))
                        == crop.assets()["glyphs.eqg"]
                    )
                    stale = tab.evaluate(
                        "({tab:state.tab,revision:state.revision,digest:state.answer.trail.digest})"
                    )
                    for width in [360, 400, 1024]:
                        tab.set_viewport_size(dict(width=width, height=800))
                        assert tab.evaluate(
                            "document.documentElement.scrollWidth <= innerWidth"
                        )
                    tab.click("#reset")
                    tab.locator("#send:enabled").wait_for()
                    with pytest.raises(ValueError):
                        srv.dispatch(
                            key, dict(stale, op="cut", step=step), lambda _: None
                        )
                    assert not errors
                finally:
                    web.close()
        finally:
            srv.shutdown()
            thread.join()
