"""No sample replies are served by the interface. Use hand-built states only to test boundaries."""

from types import SimpleNamespace as Obj
import pytest
import torch
from PIL import Image

from equisymbol import sightline_room as r
from equisymbol.visual_dialogue import (
    sightline as engine,
    sightline_session as live,
    prompt,
    session,
)


def open_tab():
    reader = engine.Reader(None, None, dict(device="cpu"), eye=object())
    return r.Tab(reader)


def test_round_trip_and_version():
    t = open_tab()
    start = t.state()
    p = t.act(
        start | dict(op="put", field="page", input=dict(kind="text", value="木林森")),
        None,
    )
    assert p["view"]["n"] == 3
    with pytest.raises(ValueError, match="changed"):
        t.act(start | dict(op="clear", field="page"), None)
    get = t.act(t.state() | dict(op="inspect", field="page", index=1), None)
    assert get["image"]
    t.act(
        t.state()
        | dict(op="edit", field="page", index=1, input=dict(kind="text", value="火")),
        None,
    )
    saved = t.act(t.state() | dict(op="save", field="page"), None)
    assert r.material(t.reader, saved["input"]).spelling() == "木火森"
    assert not t.state()["follow"]
    with pytest.raises(ValueError):
        t.act(
            t.state()
            | dict(
                op="edit", field="page", index=True, input=dict(kind="text", value="Y")
            ),
            None,
        )
    t.close()


def test_visual_cells_survive_unknown_objects():
    t = open_tab()
    photo = r.encoded(r.png(Image.new("RGB", (57, 34), "blue")))
    q = r.material(
        t.reader,
        dict(
            kind="sequence",
            value=[
                dict(kind="text", value="A"),
                dict(kind="image", value=photo),
                dict(kind="text", value="B"),
            ],
        ),
    )
    assert q.spelling() is None and len(q.glyphs) == 3
    assert r.common.unpack(t.reader, r.common.packet(q)).glyphs == q.glyphs
    first, im, last = live.mixed.runs(q)
    assert (first, im.width, im.height, last) == ("A", 57, 34, "B")
    assert q.replace(1, r.reading.spelled("C").cells[0]).spelling() == "ACB"


def test_history_excludes_unconsumed_stop():
    prefix = prompt.Prompt((7, 8, 9), ())
    ready = Obj(feedback=(20, 22, engine.prompt.END), complete=True)
    state = live.saved(prefix, ready, Obj(get_seq_length=lambda: 5))
    assert state.content.ids == (7, 8, 9, 20, 22)
    assert live.saved(prefix, Obj(complete=False), None) is None
    with pytest.raises(ArithmeticError):
        live.saved(prefix, ready, Obj(get_seq_length=lambda: 6))
    target = prompt.Prompt((7, 5, 9, 20, 22, 22), ())
    with pytest.raises(ValueError, match="Mismatched"):
        state.attach(target)
    result = live.extend(Obj(encode=lambda *a, **k: [55]), state, target)
    assert result.ids == state.content.ids + (engine.prompt.END, 55) + target.ids
    with pytest.raises(ValueError, match="No complete"):
        live.extend(None, None, target)


def test_cache_rejects_equal_length_changed_picture():
    n = engine.prompt.IMAGE_ID
    table = torch.zeros(4, 1536)
    a = prompt.Plane(table, (1, 2, 2))
    b = prompt.Plane(1 - table, (1, 2, 2))
    history = session.Past(prompt.Prompt((n, 44), (a,)), Obj(get_seq_length=lambda: 2))
    with pytest.raises(ValueError, match="Mismatched"):
        history.attach(prompt.Prompt((n, 44, 55), (b,)))


def test_corrupt_or_empty_assembly_rejected():
    t = open_tab()
    with pytest.raises(ValueError):
        r.material(t.reader, dict(kind="positioned", value={}))
    with pytest.raises(ValueError):
        r.material(t.reader, dict(kind="sequence", value=[]))
    with pytest.raises(ValueError):
        t.read(dict(follow=True), lambda x: None)
    with pytest.raises(ValueError):
        t.read(
            dict(input=dict(kind="text", value="which"), follow=True), lambda x: None
        )
    assert not t.state()["follow"] and t.reply is None


def test_transcript_keeps_a_full_sheet_and_a_second_question():
    first = prompt.Prompt((7,) * 2919, ())
    prior = live.saved(
        first,
        Obj(complete=True, feedback=(13, prompt.END)),
        Obj(get_seq_length=lambda: 2920),
    )
    tokenizer = Obj(encode=lambda *a, **k: [55])
    after = live.extend(tokenizer, prior, prompt.Prompt((8,) * 409, ()))
    assert len(after.ids) == 3331
    assert after.ids[2918:2924] == (7, 13, prompt.END, 55, 8, 8)
    with pytest.raises(ValueError, match="full"):
        live.extend(tokenizer, Obj(content=after), prompt.Prompt((9,) * 3072, ()))
    with pytest.raises(ValueError, match="Picture"):
        live.Transcript((prompt.IMAGE_ID,), ())
    assert live.saved(first, Obj(complete=True, feedback=(3,) * 4100), None) is None
