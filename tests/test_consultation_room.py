"""One random language model, real sensor, local picture and an unavailable title."""

from dataclasses import replace
from types import SimpleNamespace
from threading import Thread
from playwright.sync_api import sync_playwright
from PIL import Image
import pytest

from equisymbol import book_chat
from equisymbol.visual_dialogue import consult as c, subject
from radial.stream_folio import Glyph

pytest_plugins = ["test_visual_dialogue_session"]


@pytest.fixture
def desk(caller):
    caller.about = dict(source="Fixture", device="cpu", model="random")
    caller.detector = c.layout.detector()
    image = Image.new("RGB", (24, 24), "navy")
    mark = Glyph.from_image(image)
    slot = c.volume.Slot(
        "past", "Early print", mark, (dict(stage="past", source="local"),)
    )
    table = c.volume.Table("cloud", (slot,))
    sheet, boxes = c.print_page(table, caller.detector)
    t = subject.Head(
        c.Carrier.make(c.lexicon(), c.reading.take("cloud").glyphs), "cloud"
    )
    loc = subject.Point(None, None, None, None)
    state = SimpleNamespace(model=caller, available=True)

    def find(q):
        seen = c.Evidence(q, t, loc, "opened", table, sheet, boxes, 0.1)
        return (
            seen
            if state.available
            else replace(seen, status="absent", table=None, sheet=None, boxes=())
        )

    state.find = find
    return state


def test_no_duplicate_and_no_page_replacement(desk):
    with book_chat.Room(0, desk) as server:
        state = server.dispatch("s", dict(op="hello"), lambda e: None)
        query = dict(
            op="consult",
            question=dict(kind="text", value="What is this?"),
            tab=state["tab"],
            revision=state["revision"],
            limit=2,
        )
        for field in ("page", "follow"):
            with pytest.raises(ValueError):
                server.dispatch("s", dict(query, **{field: True}), lambda e: None)
        desk.available = False
        x = server.dispatch("s", query, lambda e: None)
        assert x["miss"] and "answer" not in x
        desk.available = True
        events = []
        y = server.dispatch("s", query, events.append)
        assert events[0]["event"] == "evidence" and events[1]["event"] == "reading"
        assert y["page"] and y["answer"]["count"] in (1, 2)
        with pytest.raises(ValueError):
            server.dispatch("s", query, lambda e: None)


def test_optional_action_in_browser(desk, tmp_path):
    with book_chat.Room(0, desk) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            with sync_playwright() as client:
                browser = client.chromium.launch(headless=True, args=["--disable-gpu"])
                page = browser.new_page(
                    viewport={"width": 1040, "height": 860}, accept_downloads=True
                )
                errs = []
                page.on("pageerror", lambda e: errs.append(str(e)))
                page.set_default_timeout(12000)
                for lang, width in (("en", 1040), ("zh", 390)):
                    page.set_viewport_size({"width": width, "height": 800})
                    page.goto(f"http://127.0.0.1:{server.server_port}/?lang={lang}")
                    page.locator("#send:enabled").wait_for()
                    page.locator("#limit").evaluate(
                        "(s)=>{s.add(new Option('2','2'));s.value='2'}"
                    )
                    page.locator("#question").fill("Tell me about cloud")
                    page.locator("#books").click()
                    page.locator(".actions, #error:not(:empty)").first.wait_for()
                    assert not page.locator("#error").inner_text(), page.locator(
                        "#error"
                    ).inner_text()
                    page.wait_for_function(
                        "document.querySelector('.citation canvas')?.width===24"
                    )
                    assert page.evaluate(
                        "document.documentElement.scrollWidth<=innerWidth"
                    )
                    with page.expect_download() as d:
                        page.locator(".citation .outline").click()
                    f = tmp_path / (lang + ".eqg")
                    d.value.save_as(f)
                    assert c.reading.opaque(f.read_bytes()).cells[
                        0
                    ].original().getpixel((0, 0)) == (0, 0, 128, 255)
                    page.locator("#reset").click()
                    page.locator("#intro").wait_for()
                    assert page.locator(".citation").count() == 0
                assert not errs
                browser.close()
        finally:
            server.shutdown()
            worker.join()
