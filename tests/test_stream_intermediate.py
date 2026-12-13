from dataclasses import replace
from functools import lru_cache

from PIL import Image
import torch
import pytest

from radial.stream_codec import START, USER, END, ASSISTANT
from radial.stream_folio import Folio, Glyph
from radial.stream_intermediate import (
    Bridge,
    NativePen,
    open_observations,
    replace_row,
    save_observations,
)
from radial.stream_language import StreamLM, LanguageConfig
from radial.stream_selection_base import lexicon
from radial.stream_optical_words import Readings

parts = lru_cache(maxsize=1)(lexicon)


def test_file_has_no_spelling_and_is_bound_to_ordered_pixels():
    mat = torch.rand(2, 384)
    _, joint = parts()
    f = joint.alphabet.spelling.render("⿰日".encode())
    k = "00" * 32
    wire = save_observations(f, k, mat)
    assert torch.equal(open_observations(f, k, wire), mat)
    for other, tag, file in [
        (Folio(f.cells[::-1]), k, wire),
        (f, "11" * 32, wire),
        (f, k, wire[:-1]),
        (f, k, wire[:80] + bytes([wire[80] ^ 2]) + wire[81:]),
    ]:
        with pytest.raises(ValueError):
            open_observations(other, tag, file)
    for bad in (
        mat[:1],
        mat.fill_(float("nan")),
        torch.full((2, 384), float("inf")),
        torch.full((2, 384), -50.0),
    ):
        with pytest.raises(ValueError):
            save_observations(f, k, bad)


class Probe:
    digest = "fe" * 32

    def observe(self, items):
        return [torch.zeros((len(f), 384)) for f in items]

    def project(self, items, measurements):
        (f,) = items
        (data,) = measurements
        assert all(c.text != "佯" for c in f.cells)
        return [
            Readings(
                f,
                self.digest,
                "".join("乙" if x else "甲" for x in data[:, 0]),
                b"\0" * 4 * len(f),
                (0.96, 0.41),
                (0.03, 0.31),
            )
        ]


def test_decoding_can_change_without_editing_the_unlisted_drawing():
    _, joint = parts()
    g = Glyph.from_image(Image.new("RGBA", (13, 17), (15, 40, 180, 53)), text="佯", suggested="牛")
    f = Folio((replace(joint.alphabet.spelling.cell("猫"), text="佯"), g))
    bridge = Bridge(joint, Probe())
    origin = bridge.interpret(f)
    assert origin.decide("exact") == ("猫", None)
    assert origin.decide() == ("猫", None)
    assert origin.decide("forced") == ("猫", "甲")
    assert origin.decide("optical") == ("甲", "甲")
    assert origin.materialize(joint).cells[1].rgba == g.rgba
    new = replace_row(origin.features, 0, torch.ones(1, 384))
    edited = bridge.interpret(f, new)
    assert edited.changed == (0,) and edited.decide() == ("乙", None)
    assert edited.decide("exact") == origin.decide("exact")
    assert edited.materialize(joint, "forced").project() == "乙甲"
    assert (
        bridge.interpret(f).eyes.original.fingerprint
        == f.fingerprint
        == edited.eyes.original.fingerprint
    )
    with pytest.raises(ValueError):
        replace_row(origin.features, -1, new[:1])


def test_ordinary_answer_recovers_every_address_after_drawing(monkeypatch):
    torch.manual_seed(671)
    codec, joint = parts()
    model = (
        StreamLM(LanguageConfig(width=24, heads=3, kv=1, hidden=32, depth=4, repeat=1, context=64))
        .eval()
        .requires_grad_(False)
    )
    w = NativePen(joint, model, codec)
    from radial.stream_visible_law import Book

    observe = Book.receive
    observed = []

    def checked(book, ink):
        assert observed.pop() == ink.surface.fingerprint
        return observe(book, ink)

    monkeypatch.setattr(Book, "receive", checked)

    def show(k, m):
        observed.append(m.surface.fingerprint)

    for text in ("A cat sleeps.", "古代的河水。", "日月" * 80):
        q = joint.alphabet.spelling.render(text.encode())
        r = w.generate(q, limit=12, listen=show)
        ids = [START, USER, *codec.encode(text)[-48:], END, ASSISTANT]
        d = w.decoder.generate(ids, limit=12, wire=True)
        assert tuple(d.ids) == r.ids and d.text == r.text and r.visual.project() == r.text
        assert not observed
        assert r.dropped == max(0, len(codec.encode(text)) - 48)
        assert len(r.before) == sum(i[0] for i in r.ends)
