"""Exercise reuse at a narrow viewport, through the same public packet as a saved question."""

from threading import Thread
from playwright.sync_api import sync_playwright

from equisymbol import reading, reading_room, page_room
from equisymbol.visual_dialogue import layout, reading as boundary

pytest_plugins = ["test_visual_dialogue_session"]


def test_inserted_question_remains_lossless(caller, tmp_path):
    caller.about = dict(source="Fixture", device="cpu", model="random")
    caller.detector = layout.detector()
    reader = reading.Reader(caller)
    image = reading_room.UI.parent / "sight_ui/examples/train-page-0.png"
    with page_room.Room(0, reader) as srv:
        server = Thread(target=srv.serve_forever)
        server.start()
        try:
            with sync_playwright() as b:
                app = b.chromium.launch(headless=True, args=["--disable-gpu"])
                try:
                    tab = app.new_page(
                        viewport=dict(width=390, height=844), accept_downloads=True
                    )
                    tab.set_default_timeout(12000)
                    errors = []
                    tab.on("pageerror", lambda e: errors.append(str(e)))
                    tab.goto(f"http://127.0.0.1:{srv.server_port}/?lang=en")
                    tab.locator("#send:enabled").wait_for()
                    tab.locator("#limit").evaluate(
                        "s=>s.add(new Option('2','2',true,true))"
                    )
                    tab.fill("#question", "A")
                    tab.locator("#inlineFile").set_input_files(image)
                    tab.locator(".miniature").first.wait_for()
                    tab.click("#send")
                    tab.locator(".choose-ink:enabled").wait_for()
                    tab.fill("#question", "View !")
                    tab.locator("#question").evaluate("x=>x.setSelectionRange(5,5)")
                    tab.click(".choose-ink")
                    tab.select_option("#pickInk select", "question")
                    grid = tab.locator(".pick-grid button")
                    grid.nth(1).click()
                    assert grid.nth(1).get_attribute("aria-pressed") == "true"
                    assert tab.locator("#pickInk").evaluate(
                        "d=>d.scrollWidth<=d.clientWidth+1"
                    )
                    tab.click("#reuseInk")
                    tab.locator("#pickInk").wait_for(state="hidden")
                    tab.locator(".miniature").first.wait_for()
                    assert tab.input_value("#question").startswith("View 〔")
                    tab.click("#send")
                    tab.locator("article:nth-of-type(2) .choose-ink:enabled").wait_for()
                    with tab.expect_download() as dl:
                        tab.get_by_role(
                            "button", name="Save question", exact=True
                        ).click()
                    raw = tmp_path / "second.eqg"
                    dl.value.save_as(raw)
                    expected = reader.compose("View ", image.read_bytes(), "!")
                    assert boundary.opaque(raw.read_bytes()) == expected.glyphs
                    assert not errors
                finally:
                    app.close()
        finally:
            srv.shutdown()
            server.join()


def test_cli_needs_no_photograph(tmp_path, monkeypatch):
    import pytest
    from contextlib import nullcontext

    runs = []
    monkeypatch.setattr(reading, "open_reader", lambda **kw: nullcontext(kw))
    monkeypatch.setattr(
        reading,
        "write_answer",
        lambda owner, parts, **opts: runs.append([owner, parts, opts]),
    )
    args = [
        "--text",
        "在哪里？",
        "--page-text",
        "五月在长沙。",
        "--out",
        str(tmp_path / "reply"),
    ]
    reading.main(args)
    assert len(runs) == 1 and runs[0][0]["model"] == "public"
    assert runs[0][1] == ["在哪里？"] and runs[0][2]["page"] == "五月在长沙。"
    for flags in (args + ["--page", "extra"], args[2:], args[:3] + [" "] + args[4:]):
        with pytest.raises(SystemExit):
            reading.main(flags)
    assert len(runs) == 1
