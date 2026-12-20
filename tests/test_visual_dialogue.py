from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from equisymbol.visual_dialogue import ink
from equisymbol.visual_dialogue.surface import SIZE, Surface, partner
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon, Pieces
from radial.stream_folio import Folio, Glyph, png
from radial.stream_visible_law import Edge


def test_stream_is_not_a_side_channel():
    s = "A garden 园\nin spring."
    f = ink.typeset(s)
    assert f == ink.typeset(Pieces.external((s.encode()[:2], s.encode()[2:])))
    g = Folio(tuple(replace(c, text="錯", line=11, suggested="x") for c in f.cells))
    assert ink.visual_hash(ink.snapshot(f)) == ink.visual_hash(ink.snapshot(g))
    c = Carrier.make(lexicon(), f)
    assert c.unidentified
    assert ink.snapshot(c.ink).tobytes() == ink.snapshot(f).tobytes()
    blue = Glyph.from_image(Image.new("RGBA", (20, 33), "blue"))
    edited = Folio(f.cells[:1] + (blue,) + f.cells[2:])
    assert ink.snapshot(edited).tobytes() != ink.snapshot(f).tobytes()
    assert (
        ink.photo(png(ink.snapshot(edited))).tobytes() == ink.snapshot(edited).tobytes()
    )


def test_newlines_survive_renaming():
    x = ink.typeset("中\nA\n国")
    y = ink.typeset("中A国")
    assert ink.compose(x).height > ink.compose(y).height
    assert ink.snapshot(y, serif=True, damage=7).mode == "RGB"
    assert ink.supported("茶百道 and чай")
    assert not ink.supported(chr(0x10FFFF))
    with pytest.raises(ValueError):
        ink.snapshot(chr(0x10FFFF))
    with pytest.raises(ValueError):
        ink.snapshot("")


def test_exact_clipped_raster_and_alpha():
    ra = Image.new("RGBA", (1, 12), (255, 12, 12, 0))
    assert ink.photo(png(ra)).getpixel((0, 1)) == (255, 255, 255)
    assert min(ink.snapshot(png(ra)).size) >= 64
    fp = BytesIO()
    ra.save(fp, format="GIF")
    with pytest.raises(ValueError):
        ink.photo(fp.getvalue())


def test_partner_maxima_and_boundaries():
    s = Surface()
    base = s.index
    assert len(base.table) == 17957
    rng = np.random.default_rng(37)
    for density in (False, True):
        for i in range(9):
            raw = rng.integers(-30, 30, SIZE).astype(float)
            if not density:
                raw[rng.choice(base.count - 2, 4, replace=False)] = 50.0
            raw[151644:] = 1e30
            raw[151645] = 60 if i == 0 else -1
            p = s.propose(raw)
            raw[151644] = -np.inf
            prior = s.book.walk(s.book.law(raw[:151646]), "path")
            assert p.boundary == prior.boundary and p.surface == prior.surface
            assert s.book.receive(p) == s.book.receive(prior)
    with pytest.raises(ValueError):
        s.propose(np.full(SIZE, -np.inf))
    with pytest.raises(ValueError):
        s.propose(np.zeros(32))


def test_no_token_needed_before_output_and_intervene():
    idx = partner()
    current = []
    alphabet = idx.joint.alphabet
    (i,) = alphabet.encode("x")
    force = idx.joint.alphabet.spelling.cell("A").anonymous()

    def see(t, stroke):
        assert len(s.ids) == t
        current.append(stroke.surface)

    def override(t, prefix, menu):
        if t == 0:
            return Edge(cell=force) if len(prefix) == 0 else Edge(boundary="word")

    s = Surface(before_feedback=see, intervene=override)
    raw = np.zeros(SIZE)
    raw[i] = 40
    code = s.step(raw)
    assert code != i and current[0].cells == (force,)
    assert s.finish().text == "A"
    assert s.finish().stop == "cap"
    assert not s.finish().complete


def test_mixed_language_exact_recovery_and_broken_prefix():
    text = "wheat and 生姜𘯇!"
    s = Surface()
    tokens = s.index.joint.alphabet.encode(text)
    raw = np.zeros(SIZE, dtype=np.float32)
    split = False
    for j in (*tokens, 151645):
        raw.fill(0)
        raw[j] = 1
        assert s.step(raw) == j
        split |= s.finish().text is None
    assert split
    a = s.finish()
    assert a.complete and a.text == text and a.displayed.characters == tuple(text)
    assert a.raw.fingerprint != a.displayed.ink.fingerprint
    assert Carrier.receive(lexicon(), a.displayed.payload).ink == a.displayed.ink
    with pytest.raises(ValueError):
        s.step(raw)


def test_empty_answer_still_preserves_eos():
    s = Surface()
    raw = np.zeros(SIZE)
    raw[151643] = 1
    assert s.step(raw) == 151643
    a = s.finish()
    assert a.stop == "stop" and not a.text and not len(a.displayed.ink)


def test_joined_scripts_keep_their_shapes():
    for word in ["بستان", "शब्द", "אור", "é"]:
        assert ink.supported(word)
        assert len(ink.typeset(word)) == 1
        pixels = ink.snapshot(word)
        assert pixels.getextrema()[0][0] < 90
    assert len(ink.typeset("茶壶")) == 2


def test_donors_are_the_next_different_page():
    from research.visual_dialogue.reserve import donors

    rows = [
        dict(task="reading", subset="one", id=n, slot=slot, family=f, page_rgb=f)
        for n, (f, slot) in enumerate(
            [("a", 0), ("a", 1), ("b", 0), ("b", 1), ("c", 0)]
        )
    ]
    donors(rows)
    assert [r["donor"] for r in rows] == [2, 2, 4, 4, 0]
    assert [r["replacement"] for r in rows] == ["b", "b", "c", "c", "a"]
