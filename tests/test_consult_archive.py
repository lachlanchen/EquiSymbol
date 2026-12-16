"""Archive selection must not learn an answer, a previous turn or a dictionary address."""

from collections import Counter, defaultdict
from hashlib import sha256
from types import SimpleNamespace

import pytest

from radial.stream_codec import START, USER, END, SOURCE, ASSISTANT, READ
from radial.stream_dialogue import ADDRESS, SUPERVISE
from radial.stream_folio import Folio, Glyph
from research.glyph_law.consult.corpus import Item, question, reserve, side, report, fingerprint
from PIL import Image


class OnlyInput:
    def decode(self, ids):
        assert ids == [17, 18]
        return "日A"


def test_first_turn_role_bits():
    visible = [START, USER, ADDRESS | 17, ADDRESS | 18, END]
    for k, expected in ((0, False), (3467, False), (READ, True)):
        header = [*visible, ASSISTANT, k | SUPERVISE]
        assert question(header + [object()], OnlyInput()) == ("日A", expected)
        assert question(header[:-1] + [k, object()], OnlyInput()) is None
        assert question([*visible, SOURCE, 1, END, *header[5:]], OnlyInput()) is None
        assert question([*visible[:-1], 17, END, *header[5:]], OnlyInput()) is None
        assert question(header[:6], OnlyInput()) is None
    assert question(header, SimpleNamespace(decode=lambda ids: "問" * 257)) is None
    assert question([START, USER, ADDRESS | END, END, ASSISTANT, 1 | SUPERVISE], OnlyInput()) is None


def test_order_remove_conflicts_before_capping_families():
    def one(k, text, a=True):
        family = k.to_bytes(16, "big")
        return Item(family, "task", side(family), a, k, sha256(text.encode()).digest(), len(text))

    chosen, conflicts = reserve(
        [
            one(1, "日"),
            one(2, "日", False),
            one(3, "日"),
            one(1, "b"),
            one(1, "c"),
            one(1, "d", False),
            one(3, "d", False),
            one(3, "e"),
        ],
        defaultdict(Counter),
    )
    assert chosen == [one(1, "b"), one(1, "d", False), one(3, "e")]
    assert conflicts == 1 and report(chosen)["opposite_role_families"] == 1
    with pytest.raises(ValueError):
        side(b"short")


def test_ink_not_unicode_controls_duplicate_check():
    def cell(c):
        return Glyph.from_image(Image.new("L", (13, 15), color=ord(c) % 2)).anonymous()

    derive = fingerprint(SimpleNamespace(typed=cell))
    assert derive("ad") == derive("cf") != derive("fa")
    assert derive("ad").hex() == Folio((cell("a"), cell("d"))).fingerprint
