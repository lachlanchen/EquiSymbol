from types import SimpleNamespace as NS
from radial.stream_indication import reading
from radial.stream_folio import Folio, Glyph
from radial.stream_spot import Span


def test_no_private_character_for_unknown_ink():
    c = Glyph(2, 1, b"12345678")
    f = Folio((c,))
    j = NS(known=lambda _: None)
    where = Span("subject", 0, 1, f, 0.8, 0.2)
    capture = NS(folio=f, view=NS(text="\ufffc"))
    assert reading(j, where, capture) == (None, "unread")
    capture.view.text = "𦕓"
    assert reading(j, where, capture) == ("𦕓", "whole-image")
    j.known = lambda _: "A"
    assert reading(j, where, capture) == ("A", "alphabet")


def test_cannot_take_part_of_a_misaligned_optical_label():
    c = Glyph(2, 1, b"12345678")
    f = Folio((c, c, c))
    j = NS(known=lambda _: None)
    capture = NS(folio=f, view=NS(text="AB"))
    where = Span("subject", 0, 1, f.take([0]), 0.77, 0.16)
    assert reading(j, where, capture) == (None, "unread")
    capture.view.text = "XAB"
    assert reading(j, where, capture) == ("X", "aligned")
