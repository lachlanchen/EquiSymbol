"""Tests for the foreground application boundary. The tiny stubs never grade a model."""

from contextlib import contextmanager
from http.client import HTTPConnection
from io import BytesIO
import json
from threading import Thread
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from equisymbol.document_eye import room
from equisymbol.language import see
from equisymbol.visual_dialogue import layout


class Spy:
    def __init__(self, net):
        self.net = net
        self.seen = []
        self.reset()

    def reset(self):
        self.ready = False
        self.n = 0
        self.src = None

    def ask(self, q, *, page=None, follow=False):
        self.seen.append((q, page, follow))
        if follow:
            assert self.ready and not page
        else:
            assert not self.ready
            self.src = (
                dict(
                    rgb=room.pages.identity(room.placed.image(page)), kind="positioned"
                )
                if page is not None
                else None
            )
        self.n += 1
        if q == "interrupt":
            raise ValueError("conversation is full")
        self.ready = q != "cap"
        return room.runtime.Envelope(dict(page=self.src, number=self.n, sha256={}), {})


@pytest.fixture
def reader(monkeypatch):
    monkeypatch.setattr(room.conversation, "Conversation", Spy)
    monkeypatch.setattr(room.anchors, "attach", lambda *args: None)
    return room.Workspace(
        NS(
            writer=NS(see=lambda im: see(layout.Page.take(im, ()))),
            shelf=False,
            about={},
            eye=object(),
        )
    )


def test_key_rotation_and_ttl(reader, monkeypatch):
    timer = [100]
    monkeypatch.setattr(room, "monotonic", lambda: timer[0])
    one = reader.fresh("first")
    assert one["continuation"] and one["ttl"] == 120
    assert reader.follow("spoof", "0" * 64) == dict(error="expired")
    two = reader.follow("second", one["continuation"])
    assert two["record"]["number"] == 2 and one["continuation"] != two["continuation"]
    assert reader.follow("stale", one["continuation"]) == dict(error="expired")
    assert len(reader.talk.seen) == 2
    timer[0] += 120
    assert reader.follow("late", two["continuation"]) == dict(error="expired")
    assert not reader.talk.ready and reader.address is None


def test_interruption(reader):
    assert reader.fresh("cap")["continuation"] is None
    k = reader.fresh("first")["continuation"]
    assert reader.follow("interrupt", k) == dict(error="full")
    assert reader.follow("hello", k) == dict(error="expired")
    k = reader.fresh("third")["continuation"]
    reader.fresh("other tab")
    assert reader.follow("hi", k) == dict(error="expired")


def test_page_choice(reader):
    first = Image.new("RGB", (64, 80), "blue")
    second = Image.new("RGB", (64, 80), "red")
    doc = BytesIO()
    first.save(doc, "PDF", save_all=True, append_images=[second])
    raw = doc.getvalue()
    pic = room.library.reopen(raw, 1)
    key = room.pages.identity(pic)
    page = NS(key=key, picture=pic)
    vol = NS(
        identities=["a", key],
        directory={"source_sha256": "file"},
        page=lambda i: page,
        select=lambda eye, q: (
            dict(ties=2, selected=2, order=[2, 1], scores=[1.0, 1.0]),
            page,
        ),
    )
    reader.net.page = lambda pdf: vol
    a = reader.fresh("question", page=raw)
    cite = a["record"]["citation"]
    assert (
        cite["rgb"] == key
        and cite["pdf"] == room.pages.sha(raw)
        and cite["rank"]["ties"] == 2
    )
    f = reader.follow("continue", a["continuation"])
    assert f["record"]["citation"] == cite and reader.talk.seen[-1][1] is None
    selected = reader.fresh("question", page=raw, selection=dict(page=2))["record"][
        "citation"
    ]
    assert selected["rank"] is None
    assert selected["number"] == 2 and selected["rgb"] == key
    assert selected["pdf"] == cite["pdf"] and selected["count"] == 2
    with pytest.raises(ValueError):
        reader.fresh("x", page=raw, selection=dict(page=True))
    with pytest.raises(ValueError):
        reader.fresh("x", page=raw, selection=dict(page=3))
    with pytest.raises(ValueError):
        reader.fresh("x", selection=dict(book="/etc/files"))
    with pytest.raises(ValueError):
        reader.fresh("x", selection=dict(path="guess"))
    page.key = "bad"
    with pytest.raises(ArithmeticError):
        reader.fresh("x", page=raw)


@contextmanager
def live(work):
    with room.Application(work, 0) as app:
        thread = Thread(target=app.serve_forever, args=(0.04,), daemon=True)
        thread.start()
        try:
            yield app
        finally:
            app.shutdown()
            thread.join(5)
            app.forget()
            assert not thread.is_alive()


def test_boundary(reader):
    with live(reader) as app:

        def call(url, data=None, origin=None):
            link = HTTPConnection(app.host, timeout=4)
            h = {
                "Content-Type": "application/json",
                "Origin": origin or "http://" + app.host,
            }
            try:
                link.request(
                    "GET" if data is None else "POST",
                    url,
                    None if data is None else json.dumps(data),
                    headers=h,
                )
                resp = link.getresponse()
                assert resp.getheader("Cache-Control") == "no-store"
                return resp.status, resp.read()
            finally:
                link.close()

        for url in (
            "/",
            "/room",
            "/model",
            "/desk",
            "/desk.css",
            "/room.css",
            "/room.js",
        ):
            assert call(url)[0] == 200
        assert call("/library")[0] == 404 and call("/../room.py")[0] == 404
        q = dict(kind="text", value="what")
        start = dict(room="new", mode="discuss", question=q)
        assert (
            call("/read", start, "http://not-here.invalid")[0] == 403
            and not reader.talk.seen
        )
        assert call("/read", dict(start, path="local.pdf"))[0] == 400
        key = json.loads(call("/read", start)[1])["continuation"]
        next_ = dict(room="follow", continuation=key, question=q)
        assert call("/read", dict(next_, page=q))[0] == 400
        assert json.loads(call("/read", next_)[1])["record"]["number"] == 2
        assert json.loads(call("/read", next_)[1]) == dict(error="expired")
        assert call("/forget", {})[0] == 200 and reader.ticket is None
        key = json.loads(call("/read", start)[1])["continuation"]
        app.workspace.until = 1
        app.service_actions()
        assert reader.ticket is None and not reader.talk.ready


def test_restrict_links_to_same_raster():
    from radial.stream_folio import png

    pic = Image.new("RGB", (60, 90), "blue")
    key = room.pages.identity(pic)
    assert room.anchors.rendered(png(pic), key).tobytes() == pic.tobytes()
    page = NS(stamp=42, validate=lambda: None)
    saved = room.anchors.Capture(key, page)
    changed = room.runtime.Envelope(dict(follow=True, page={"rgb": "other"}), {})
    with pytest.raises(ArithmeticError):
        room.anchors.attach(NS(stamp=42), changed, saved)
    with pytest.raises(ArithmeticError):
        room.anchors.rendered(png(pic), "another")
    a = room.runtime.Envelope(dict(follow=True, page=dict(rgb=key)), {})
    assert room.anchors.attach(NS(stamp=42), a, None) is None
    assert a.record["links"]["status"] == "page_limit"


def test_preserve_unmatched_text_when_page_too_large():
    from radial.stream_folio import png

    pic = Image.new("RGB", (60, 90), "blue")
    key = room.pages.identity(pic)

    def reject(raw):
        raise ValueError("page too large")

    reply = room.runtime.Envelope(
        dict(page=dict(rgb=key), follow=False, answer={"text": "X"}),
        {"page.png": png(pic)},
    )
    assert room.anchors.attach(NS(page=reject), reply, None) is None
    assert (
        reply.record["links"]["status"] == "unsupported"
        and reply.record["answer"]["text"] == "X"
    )


def test_explicit_screen_mode(reader):
    with pytest.raises(ValueError, match="screenshot"):
        reader.fresh("Why?", mode="screenshot")
    reader.net.about["modes"] = ["extract", "screenshot"]
    with pytest.raises(ValueError, match="page"):
        reader.fresh("Why?", mode="screenshot")
    seen = []

    def ask(q, *, page, mode):
        seen.append((q, page, mode))
        return NS(
            record=dict(
                mode=mode,
                evidence={"question": {"rgb": "aa"}},
                written={mode: {"question": "aa"}},
            ),
            files={},
        )

    pic = Image.new("RGB", (64, 80), "blue")
    reader.net.ask = ask
    out = reader.fresh("Why?", page=pic, mode="screenshot")
    assert out["continuation"] is None
    assert len(seen) == 1 and seen[0][2] == "screenshot"
    assert room.pages.identity(seen[0][1]) == room.pages.identity(pic)
    assert reader.address is None


def test_screenshot_requires_writer():
    with pytest.raises(ValueError, match="GPU"):
        with room.opened(cpu=True, screenshot=True):
            pytest.fail("CPU accepted the update")
