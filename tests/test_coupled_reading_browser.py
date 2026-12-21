"""Spot-check anonymous evidence and rejection of accidental UI data leakage."""

from types import SimpleNamespace
from PIL import Image
import pytest
from equisymbol import reading_lab as u
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue.workspace import decoded
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio


def test_illustrated():
    shell = u.shell()
    for file in ("app.js", "desk.js", "coupled.js", "coupled.css"):
        assert shell.count(f'"/{file}"'.encode()) == 1
    assert b"lawson.jpg" not in shell
    assert not any("lawson" in k for k in u.ASSETS)


def test_wrong_photo_rejected():
    page = Image.new("RGB", (16, 16), "#700241")
    crop = page.crop((4, 5, 8, 10))
    packet = Carrier.make(lexicon(), Folio((Glyph.from_image(crop),)))
    data = SimpleNamespace(
        packets={"w": packet.payload},
        boxes=[(4, 5, 8, 10)],
        fields=[dict(site=1, answer=None, witness="w")],
    )
    item = u.receipt(data, page)["fields"][0]
    assert (
        item["answer"] is None and decoded(item["witness"]["stream"]) == packet.payload
    )
    with pytest.raises(ValueError):
        u.receipt(data, Image.new("RGB", page.size))


def test_state_first():
    tab = SimpleNamespace(token="abc", epoch=1, slot={"page": None})
    with pytest.raises(ValueError, match="changed"):
        u.Tab.act(tab, {"op": "evidence", "tab": "def", "version": 1}, None)
    with pytest.raises(ValueError, match="photograph"):
        u.Tab.act(tab, {"op": "evidence", "tab": "abc", "version": 1}, None)
    tab.slot["page"] = object()
    with pytest.raises(ValueError, match="original"):
        u.Tab.act(tab, {"op": "amounts", "tab": "abc", "version": 1, "input": {}}, None)
