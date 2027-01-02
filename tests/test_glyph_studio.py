"""Single-drawing requests keep their pixels at each boundary."""

from threading import RLock
from types import SimpleNamespace as NS
import urllib.request

import numpy as np
from PIL import Image
import pytest

from equisymbol.glyph_studio import profile, illustrated as art, serve
from equisymbol.glyph_studio.__main__ import parse
from equisymbol.studio_ink import desk, active, strip
from equisymbol.paired_stream import PairedStrip


@pytest.fixture
def app():
    # No model or task state. Inference tests below supply explicit fixture scores.
    return art.Studio(desk.Studio(NS(lock=RLock(), writer=None, update="test")), "draw")


def drawings(duplicate=False):
    a = Image.new("RGB", (19, 9), "#10665f")
    b = Image.new("RGB", (17, 21), "#944771")
    return strip.with_drawings("First {1} and then {2}.", [a, a if duplicate else b])


def test_empty_selection_and_camera_free_read(app):
    z = app.submit("No illustrations here.", "answer", "Which?", layout="arthan")
    assert z.report["candidates"] == [] and z.reply is None and z.citation is None
    assert z.report["writing"] == {"intervals": [], "stop": "no_drawing"}
    assert z.report["status"] == "declined"
    raw = drawings()
    case = app.submit(raw, "read", layout="artlatin")
    assert case.report["candidates"] == [6, 17] and case.source.eqr == raw
    part = app.submit(raw, "read")
    assert part.source.eqr == raw


@pytest.mark.parametrize("duplicate", [False, True])
def test_pick_given_two_visually_unnamed_marks(app, monkeypatch, duplicate, tmp_path):
    raw = drawings(duplicate)
    selected = PairedStrip.loads(raw).select(17, 18)
    req = NS(
        ids=(4, 12, 1, 3),
        sites=(1, 2),
        actions=(12, 12 if duplicate else 13),
        verify=lambda *args: None,
    )
    monkeypatch.setattr(art.sight.Request, "from_packet", lambda *args: req)
    checked = []

    def reader(net, batch):
        assert batch == [req]
        checked.append(net)
        return [np.array([-0.3, 0.9])]

    monkeypatch.setattr(art.sight, "observe", reader)
    monkeypatch.setattr(
        app,
        "restore",
        lambda: (NS(book=None, net="fixture"), NS(scores=lambda arr: arr)),
    )
    ans = app.submit(
        raw, "answer", "Which is second?", layout="artlatin", temporary=True
    )
    assert checked == ["fixture"] and ans.report["writing"]["intervals"] == [[17, 18]]
    assert ans.report["writing"]["stop"] == "single_selection"
    assert ans.reply.eqr == ans.citation.eqr == selected.eqr
    ans.save(tmp_path / "export")
    assert (tmp_path / "export/answer/reading.eqr").read_bytes() == selected.eqr
    assert (tmp_path / "export/citation/reading.eqr").read_bytes() == selected.eqr
    z = app.submit(selected.eqr, "read", layout="arthan")
    assert z.source.eqr == selected.eqr and z.report["candidates"] == [0]


def test_field_provenance_and_replay(app, monkeypatch):
    img = Image.new("RGBA", (45, 12), "white")
    stream = PairedStrip.loads(drawings())
    calls = []

    def observe(eye, page):
        calls.append((eye, page))
        return art.page.Combined(
            stream, (), (6, 17), img.size, "test", "fixture", len(stream)
        )

    monkeypatch.setattr(app.app, "sensor", lambda key: "mock-" + key)
    monkeypatch.setattr(art.page, "inspect", observe)
    ans = app.submit(img, "read", layout="arthan")
    assert calls == [("mock-strokes", img)]
    assert ans.report["candidate_source"] == "detected"
    assert ans.report["detector"] == art.page.DETECTOR
    assert ans.report["picture"]["source"] == art.port.stamp(stream.eqr)
    assert ans.report["picture"]["drawings"] == [6, 17]
    assert ans.source.eqr == stream.eqr


def test_validation(app):
    with pytest.raises(ValueError):
        app.submit("A", "translate", layout="artlatin")
    with pytest.raises(ValueError):
        app.submit("A", "answer", layout="artlatin")
    with pytest.raises(ValueError):
        app.submit("A", "read", "Q", layout="artlatin")
    with pytest.raises(ValueError):
        app.submit("A", "read", layout="unknown")
    z = art.Studio(app.app, None)
    with pytest.raises(ValueError):
        z.submit("A", "read", layout="arthan")


def test_entry(monkeypatch):
    monkeypatch.setattr(profile, "DRAWINGS", "draw")
    monkeypatch.setattr(profile, "SPACES", active.GAPS)
    monkeypatch.setattr(profile, "WRITING", active.WRITING)
    p, q, opt = parse(["--text", "page", "--question", "what", "--find", "latin"])
    assert (
        opt.layout == "artlatin"
        and opt.mode == "answer"
        and p == "page"
        and q == "what"
    )
    _, _, opt = parse(["--file", "page.png", "--find", "han"])
    assert opt.layout == "arthan" and opt.mode == "read"
    with pytest.raises(SystemExit):
        parse(["--text", "a", "--find", "han", "--layout", "rows"])
    with pytest.raises(SystemExit):
        parse(["--text", "a", "--find", "han", "--mode", "translate"])
    monkeypatch.setattr(profile, "DRAWINGS", None)
    with pytest.raises(SystemExit):
        parse(["--text", "a", "--find", "latin"])


def test_page_handlers(app):
    for enabled in [True, False]:
        app.digest = "fixture" if enabled else None
        with serve.foreground(app) as url:
            with urllib.request.urlopen(url.url + "/studio.js", timeout=3) as response:
                script = response.read()
                assert (b"artlatin" in script) == enabled
                assert script.startswith((serve.server.UI / "studio.js").read_bytes())
                assert response.headers.get("Cache-Control") == "no-store"
