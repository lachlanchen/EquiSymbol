from types import SimpleNamespace
from threading import Thread
import socket

from PIL import Image
import pytest
from equisymbol import reading_desk as desk
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio

pytest_plugins = ["test_answer_region_inspect"]


@pytest.fixture
def engine(scene):
    inspector, page, q = scene
    r = inspector.reader
    r.proc.tokenizer.convert_tokens_to_ids = {
        "<|vision_end|>": 151653,
        "<|vision_start|>": 151652,
    }.__getitem__
    book = SimpleNamespace(
        reader=r, edition="commons", policy="deferred", about=r.about
    )
    return desk.Engine(r, book, inspector, desk.letter_reader.Reader(r)), page, q


def sample(a):
    glyphs = Folio(
        tuple(
            Glyph.from_image(Image.new("RGBA", (128, 128), (i, 0, 32, a)))
            for i in (17, 191, 73)
        )
    )
    p = Carrier.make(lexicon(), glyphs)
    return glyphs, desk.encoded(p.payload)


def test_plate():
    seq, raw = sample(255)
    opened = desk.plate(raw)
    assert opened.glyphs == seq and len(opened.positions) == 3
    for g, pos in zip(seq.cells, opened.positions, strict=True):
        assert opened.picture().crop(pos.box).convert("RGBA").tobytes() == g.rgba
    with pytest.raises(ValueError):
        desk.plate(sample(80)[1])


def test_side_tools_never_write_history(engine):
    e, page, q = engine
    tab = desk.Tab(e)
    events = []
    tab.slot.update(page=page, question=q)
    ask = tab.act(tab.state() | dict(op="ask", limit=4), events.append)
    reply = tab.reply
    assert ask["answer"]["opened"] and len(events) >= 2
    state = tab.chat._state
    repeated = tab.state()
    tab.act(repeated | dict(op="locate"), events.append)
    tab.act(
        dict(tab=tab.token, version=tab.epoch, op="quote", sight=True), events.append
    )
    assert (tab.reply, tab.state()) == (reply, repeated)
    assert state is tab.chat._state
    again = tab.act(repeated | dict(op="ask", limit=4), events.append)
    assert not again["answer"]["opened"]
    assert ask["answer"]["stream"] == again["answer"]["stream"]
    assert again["answer"]["reused"] > 0
    with pytest.raises(ValueError):
        tab.act(repeated | dict(op="quote"), events.append)
    with pytest.raises(ValueError):
        tab.act(tab.state() | dict(op="quote", position=2), events.append)
    x = tab.chat.storage()
    tab.replace("question", q)
    assert tab.chat.storage()["page"] == x["page"]
    tab.replace("page", None)
    assert tab.chat.storage()["bytes"] == 0


def test_different_tabs_and_shutdown(engine):
    e, page, q = engine
    with desk.Room(e, port=0) as room:
        address = room.server_address
        ids = []
        for i in range(3):
            result = room.dispatch(i, dict(op="hello"), None)
            assert result["model"]["parameters"] > 1000
            ids.append(result["tab"])
        assert len(set(ids)) == 3 and list(room.tabs) == [1, 2]
        with pytest.raises(ValueError):
            room.dispatch(2, dict(op="quote", tab=ids[1], version=0), None)
        tab = room.tabs[1][1]
        tab.act(
            tab.state()
            | dict(
                op="put", field="page", input=dict(kind="plate", value=sample(255)[1])
            ),
            None,
        )
        assert not room.tabs[2][1].state()["page"] and tab.state()["page"]
        assert tab.slot["page"].glyphs == sample(255)[0]
    assert not room.tabs
    with socket.socket() as probe:
        assert probe.connect_ex(address) != 0


def test_delegate_identity(engine):
    e, _, _ = engine
    with pytest.raises(ValueError):
        desk.Engine(e.reader, SimpleNamespace(reader=None), e.photo, e.letters)


def test_shell(engine, tmp_path, monkeypatch):
    from playwright.sync_api import sync_playwright

    e, _, _ = engine
    # The smoke test has a small real vision transformer and the line detector.
    # Its input camera just preserves the supplied pixels.
    old = e.reader.inspect

    def inspect(page):
        if isinstance(page, bytes):
            from equisymbol.visual_dialogue import ink

            return desk.reading.take(desk.layout.Page.take(ink.photo(page), ()))
        return old(page)

    monkeypatch.setattr(e.reader, "inspect", inspect)
    with desk.Room(e, port=0) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with sync_playwright() as driver:
                browser = driver.chromium.launch(headless=True, args=["--disable-gpu"])
                try:
                    p = browser.new_page(viewport=dict(width=1340, height=900))
                    p.set_default_timeout(8500)
                    errors = []
                    p.on("pageerror", lambda err: errors.append(str(err)))
                    p.goto(f"http://127.0.0.1:{server.server_port}/?lang=en")
                    p.locator('#status[data-state="on"]').wait_for()
                    p.screenshot(path=tmp_path / "home.png")
                    p.locator("#sample-quote").click()
                    p.locator("#quote").click()
                    p.locator(".quote .kind").wait_for()
                    assert not p.locator("#alert").inner_text()
                    p.locator("#query").fill("Read?")
                    p.locator(".settings summary").click()
                    p.locator("#limit").select_option("32")
                    p.locator(".settings summary").click()
                    p.locator("#send").click()
                    p.locator(".answer").first.wait_for()
                    p.locator("#language").click()
                    p.set_viewport_size(dict(width=384, height=740))
                    p.screenshot(path=tmp_path / "mobile.png", full_page=True)
                    overflow = p.evaluate(
                        """() => [...document.querySelectorAll("body *")].filter(x => x.getBoundingClientRect().right>innerWidth+1).map(x => [x.localName,x.id,x.className,x.getBoundingClientRect().right]).slice(0,12)"""
                    )
                    assert p.evaluate(
                        "document.documentElement.scrollWidth<=window.innerWidth"
                    ), overflow
                    assert not errors
                finally:
                    browser.close()
        finally:
            server.shutdown()
            thread.join()
