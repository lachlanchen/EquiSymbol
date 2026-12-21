"""Only the question may control a book decision. The book shares the session."""

from types import SimpleNamespace
from threading import Thread
from urllib.request import urlopen

import pytest
from equisymbol import catalogue_room as desk, sightline_model as app
from equisymbol.visual_dialogue import sightline as engine


class Instrument:
    def __init__(self):
        self.reader = engine.Reader(None, None, dict(device="cpu"), eye=object())
        self.seen = []

    def ask(self, question):
        self.seen.append(question)
        return SimpleNamespace(
            export=lambda: (
                {"status": "no_title"},
                {"question.png": b"picture", "input/coordinates.json": b"no"},
            )
        )


def test_same_tab_and_stale_request():
    b = Instrument()
    with desk.Room(b.reader, b, 0) as room:

        def go(msg):
            return room.dispatch("x", msg, lambda event: None)

        tab = go({"op": "hello"})
        absent = dict(op="drawings", version=tab["version"], tab=tab["tab"])
        unused = dict(absent, input=dict(kind="text", value="我想看水的字形。"))
        for broken in (
            absent,
            dict(unused, key="head"),
            dict(unused, reverse=True),
            dict(unused, version=99),
        ):
            with pytest.raises(ValueError):
                go(broken)
        result = go(unused)
        assert b.seen[0].spelling() == unused["input"]["value"]
        assert set(result["illustration"]["pictures"]) == {"question.png"}
        assert result["version"] != tab["version"] and not result["follow"]
        with pytest.raises(ValueError):
            go(unused)
        new = dict(absent, version=result["version"])
        result = go(new)
        assert b.seen[1].glyphs == b.seen[0].glyphs
        opened = go(
            dict(
                new,
                op="put",
                version=result["version"],
                field="page",
                input=dict(kind="text", value="page"),
            )
        )
        with pytest.raises(ValueError):
            go(dict(new, version=opened["version"]))
        assert len(b.seen) == 2
        go(dict(op="leave", tab=tab["tab"]))


def test_book_shares_reader():
    assert app.arguments(["--serve", "--drawings"]).drawings
    b = Instrument()
    with pytest.raises(ValueError):
        desk.Room(object(), b, 0)
    with desk.Room(b.reader, b, 0) as room:
        thread = Thread(target=room.serve_forever)
        thread.start()
        try:
            for name, needle in (
                ("", b"/library.js"),
                ("app.js", b"function ask"),
                ("library.js", b'call("drawings"'),
                ("library.css", b".book-grid"),
            ):
                with urlopen(
                    f"http://127.0.0.1:{room.server_port}/" + name, timeout=5
                ) as rr:
                    data = rr.read()
                    assert needle in data
                    assert rr.headers["Cache-Control"] == "no-store"
        finally:
            room.shutdown()
            thread.join()
