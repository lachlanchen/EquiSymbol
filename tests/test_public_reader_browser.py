"""Short random-weight dry run of the isolated browser protocol."""

from threading import Thread
from playwright.sync_api import sync_playwright
from equisymbol import reading, stream_room
from equisymbol.visual_dialogue import print_page
from research.public_reader.screen import Session
from research.public_reader.visit import same

pytest_plugins = ["test_visual_dialogue_session"]


def test_routes(caller, tmp_path, monkeypatch):
    caller.detector = None
    caller.about = dict(source="tiny", model="fixture", device="cpu")
    reader = reading.Reader(caller, camera=print_page.Camera())
    ordinary = stream_room.Chat.write

    def short(self, msg, send):
        return ordinary(self, dict(msg, limit=3), send)

    monkeypatch.setattr(stream_room.Chat, "write", short)
    with stream_room.Room(0, reader) as server:
        owner = Thread(target=server.serve_forever)
        owner.start()
        try:
            with sync_playwright() as driver:
                web = driver.chromium.launch(
                    headless=True,
                    args=["--disable-gpu", "--disable-background-networking"],
                )
                try:
                    page = web.new_page(
                        viewport={"width": 1120, "height": 860}, accept_downloads=True
                    )
                    page.set_default_timeout(16000)
                    test = Session(page, server, tmp_path)
                    page.set_default_timeout(16000)
                    result = test.run()
                    assert len(result) == 13
                    assert (
                        result["typed"]["files"]["answer.eqg"]
                        == result["again"]["files"]["page/glyphs.eqg"]
                    )
                    assert same(tmp_path / "glyph", tmp_path / "tokens")["marks"]
                finally:
                    web.close()
        finally:
            server.shutdown()
            owner.join()
