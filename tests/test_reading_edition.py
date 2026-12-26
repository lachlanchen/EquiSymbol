"""Physical answer checks and CLI bounds before installing the 8B weights."""

from dataclasses import replace
from io import BytesIO
from contextlib import nullcontext
import json
from types import SimpleNamespace as NS
from pathlib import Path

from PIL import Image
import pytest

from test_visual_library import sign
from test_inline_glyphs import drive
from equisymbol import ilm_room, ilm_reader
from equisymbol.visual_dialogue import (
    reading_edition as e,
    glyph_citations as gc,
    volume,
    surface,
    reading,
    print_run,
    exchange,
    ink_slots,
)


pytest_plugins = ["test_shared_reader"]
auth = pytest.mark.skipif(
    not Path(".local/multimodal/base/tokenizer.json").is_file(),
    reason="requires local vocabulary",
)


def fixture():
    t = volume.Table(
        "Head", tuple(sign(i, name) for i, name in enumerate(("a", "b", "c")))
    )
    return e.Sheet(t, t, dict(kind="book"))


def emit(table, text):
    ids = surface.partner().joint.alphabet.encode(text)
    pen = gc.Pen(table)
    for code in (*ids, surface.STOPS[0]):
        pen.step(drive(code))
    return pen.finish()


@auth
def test_mixed():
    table = fixture()
    msg = "水 [2] / [3] [2]"
    r = emit(table, msg)
    q = reading.take("Compare the forms.")
    a = e.Answer("opened", q, None, table, None, r, "original", {})
    info, files = a.export()
    assert info["answer"]["numbered"] == msg
    assert info["answer"]["text"] == "水 [\ufffc] / [\ufffc] [\ufffc]"
    assert [s["number"] for s in info["answer"]["aligned"]] == [2, 3, 2]
    visible = reading.opaque(files["answer.eqg"])
    assert (
        print_run.recover(
            Image.open(BytesIO(files["answer.png"])), info["answer"]["boxes"]
        )
        == visible
    )
    restored = reading.restore({"glyphs.eqg": files["answer.eqg"]})
    assert restored.spelling() is None and restored.glyphs == visible
    assert e.scan(restored, None).origin["kind"] == "glyphs"
    ui = ilm_room.pictured(a)
    assert ui["size"] == len(visible)
    json.dumps(ui, allow_nan=False)
    with pytest.raises(ArithmeticError):
        e.verify(table, replace(r, citations=r.citations[:-1]))
    with pytest.raises(ArithmeticError):
        e.verify(replace(table, table=table.table.rotated()), r)


def test_automatic_page(page, monkeypatch):
    monkeypatch.setattr(ink_slots, "locate", lambda *_: ())
    cam = NS(read=lambda _: NS(status="no_plate"))
    reg = e.scan(page, None, cam)
    assert reg.origin["kind"] == "whole" and reg.origin["camera"] == "no_plate"
    assert (
        reg.rows[0].ink.original().convert("RGB").tobytes() == page.picture().tobytes()
    )
    table = fixture().table
    leaf = NS(
        status="ready",
        arrange=lambda view: NS(table=table),
        evidence=lambda: {"turns": 1},
    )
    reg = e.scan(page, None, NS(read=lambda _: leaf), view="spelling")
    assert reg.rows == table.rows and reg.origin["view"] == "spelling"
    with pytest.raises(ValueError):
        e.printed_column(leaf, "shift")


def test_caption_failure(monkeypatch):
    # A failure to open an entry must not return an invented placement.
    key = NS(complete=False, text="missing")
    monkeypatch.setattr(gc, "title", lambda *_: key)
    assert e.open_entry(None, None, None, None, "commons") == (
        None,
        "incomplete_title",
        key,
    )
    key.complete = True
    assert (
        e.open_entry(None, None, None, NS(lookup=lambda _: None), "commons")[1]
        == "title_absent"
    )


@auth
def test_original_turn(loaded, tmp_path):
    r = ilm_reader.Reader.__new__(ilm_reader.Reader)
    r._gate = NS(base=loaded, turn=lambda ink: nullcontext())
    result = r.write("A?", limit=1)
    d = ilm_room.written(result.answer)
    json.dumps(d, allow_nan=False)
    assert d["count"] == 1
    assert d["size"] == len(result.answer.displayed.ink)

    class Base:
        about = {"parameters": 99}

        def write(self, *args, **kw):
            return result

    info, files = ilm_reader.issue(Base(), "A?", limit=1)
    exchange.save(tmp_path / "response", info, files)
    read = exchange.read("glyphs", tmp_path / "response/answer.eqg")
    assert read.payload == result.answer.displayed.payload
    assert info["system"]["parameters"] == 99


@auth
def test_actual_dispatch(loaded):
    loaded.proc.tokenizer.convert_tokens_to_ids = {
        "<|vision_start|>": 151652,
        "<|vision_end|>": 151653,
    }.__getitem__
    model = NS(
        _desk=NS(reader=loaded),
        _gate=NS(turn=lambda: nullcontext()),
        about={"parameters": 23},
    )
    with ilm_room.Room(model, 0) as room:
        session = "9" * 32
        events = []
        tab = room.dispatch(session, {"op": "hello"}, events.append)
        active = dict(
            tab=tab["tab"],
            version=tab["version"],
            op="write",
            mode="ask",
            arm="original",
            sight=True,
            input={"kind": "text", "value": "X"},
            limit=2,
        )
        out = room.dispatch(session, active, events.append)
        assert out["answer"]["hash"]
        assert events[0]["event"] == "reading" and events[-1]["event"] == "mark"
        json.dumps((events, out), allow_nan=False)
        with pytest.raises(ValueError):
            room.dispatch(session, active, events.append)
        assert room.dispatch(session, dict(op="leave", tab=tab["tab"]), events.append)[
            "closed"
        ]


def test_args(tmp_path):
    out = tmp_path / "x"
    info = ilm_reader.parse(["--ask", "水", "--out", str(out)])
    assert info.request == "水" and info.arm == "original"
    assert ilm_reader.parse(["--serve"]).serve
    assert ilm_reader.parse(["--serve", "--shelf"]).shelf
    for wrong in [
        ["--mode", "evidence"],
        ["--mode", "illustrate", "--arm", "gain"],
        ["--serve"],
        ["--limit", "0"],
        ["--port", "9123"],
    ]:
        with pytest.raises(SystemExit):
            ilm_reader.parse(["--ask", "q", "--out", str(out), *wrong])


def test_camera_excludes(monkeypatch):
    bad = NS(status="ready", arrange=lambda view: None)
    with pytest.raises(ValueError):
        e.printed_column(bad, "rotate")
    with pytest.raises(ValueError):
        e.issue(None, None, None, None)
    monkeypatch.setattr(
        ink_slots,
        "locate",
        lambda *_: (_ for _ in ()).throw(RuntimeError("redetection")),
    )
    assert e.scan(reading.take("A"), None).origin["kind"] == "glyphs"
