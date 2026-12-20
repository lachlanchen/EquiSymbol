"""Opaque signs must cross the entire channel without borrowing a text name."""

import numpy as np
from PIL import Image
import pytest

from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import volume as v
from research.visual_library import phrasing


def sign(i, name):
    im = Image.new("RGB", (26 + i, 64), "white")
    im.putpixel((3 + i, 8), (2, 3, 4))
    return v.Slot(name, name, Glyph.from_image(im), ({"key": name},))


def test_rotation_and_feedback():
    slots = (sign(1, "first"), sign(2, "last"))
    tab = v.Table("Field 1", slots)
    assert tab.select([2, 2, 1]) is None and tab.receive(None) == 0
    assert tab.select([1, 3, 3]) == slots[0].ink
    assert tab.rotated().receive(slots[0].ink) == 2
    packet, n = tab.transmit([slots[i].ink for i in [1, 0, 1]])
    assert n == (2, 1, 2) and len(packet.unidentified) == 3
    for shown in (tab, tab.rotated()):
        for labels in (True, False):
            page, boxes = shown.render(labels=labels)
            for b, s in zip(boxes, shown.rows, strict=True):
                assert Glyph.from_image(page.crop(b)) == s.ink
    with pytest.raises(ValueError):
        tab.receive(sign(0, "alien").ink)
    with pytest.raises(ValueError):
        tab.select([0, 1, np.nan])


def test_merge_unreadable_aliases():
    x, y = sign(2, "one"), sign(2, "two")
    assert x.ink == y.ink
    with pytest.raises(ValueError):
        v.Table("A", (x, y))
    (only,) = v.distinct([x, y])
    assert only.ink == x.ink and only.addresses == x.addresses + y.addresses
    assert only.reading is None


def test_new_questions_change_only_the_terms():
    row = dict(
        rank=v.rank("Test"), pool="sign", title="明", targets=["oracle", "bronze"]
    )
    questions = list(phrasing.questions(row, True))
    assert len(questions) == 4
    for a, b in [questions[:2], questions[2:]]:
        assert a["text"] != b["text"] and a["fields"][:2] == b["fields"][:2][::-1]
        for lang in (a["zh"],):
            s, t = phrasing.NAMES["oracle"][lang], phrasing.NAMES["bronze"][lang]
            swap = a["text"].replace(s, "X").replace(t, s).replace("X", t)
            assert b["text"] == swap


def test_all_supported_field_questions():
    from research.visual_library import choose

    for k, pairs in choose.KINDS.items():
        for pair in pairs:
            row = dict(title="written", pool="word", rank=v.rank(k), targets=pair)
            for held in (False, True):
                asks = list(phrasing.questions(row, held))
                assert len(asks) == (4 if held else 2)
                assert {item["fields"][0] for item in asks} == set(pair)
