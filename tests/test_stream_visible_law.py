import math
from dataclasses import replace

import numpy as np
import pytest

from radial.stream_actions import Alphabet, Spellings, mark
from radial.stream_folio import Glyph, Folio
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_visible_law import Index, Edge


@pytest.fixture(scope="module")
def alphabet():
    letters = Spellings(Tiles.load())
    words = (b"ax", b"a", b"y", b" ", b"\xe6", b"\xb0\xb4", b"\xf0")
    return Index(Joint(Alphabet(letters, words, None)), (7, 9))


def raw(p):
    return np.r_[np.log(p), [-np.inf] * (10 - len(p))]


def test_full_vs_first_mark(alphabet):
    b = alphabet.book()
    law = b.law(raw([0.3, 0.3, 0.4]))
    seen = []

    def read(prefix, menu):
        seen.append((prefix, menu.top()))

    full = b.walk(law, "path", read)
    short = b.walk(law, "mass")
    assert b.receive(full) == 2 and b.receive(short) == 1
    assert math.exp(full.logp) == pytest.approx(0.4)
    assert math.exp(short.logp) == pytest.approx(0.3)
    assert math.exp(seen[0][1][0][1]) == pytest.approx(0.6)
    assert seen[0][1][0][0].digest() == short.surface.cells[0].digest
    assert seen[1][0].fingerprint == full.surface.fingerprint
    assert all(g.text is None for g in short.surface.cells)
    assert short.steps[-1].label == "word"
    assert b.receive(b.walk(b.law(raw([0.5, 0.5])))) == 0


def test_rare_mark_and_rejected_injection(alphabet):
    b = alphabet.book()
    c = Edge(cell=alphabet.joint.alphabet.spelling.cell("y"))
    law = b.law(np.r_[0.0, -1.0, -2400.0, [-np.inf] * 7])
    ans = b.walk(law, visit=lambda prefix, m: None if prefix else c)
    assert b.receive(ans) == 2
    assert ans.logp == pytest.approx(-2400.0 - math.log1p(math.exp(-1.0)))
    with pytest.raises(ValueError, match="No such"):
        b.walk(b.law(raw([1.0])), visit=lambda p, m: c)
    with pytest.raises(ValueError, match="external stop"):
        b.walk(law, visit=lambda p, m: Edge(boundary="close"))
    with pytest.raises(ValueError):
        b.law(np.ones(10))
    with pytest.raises(ValueError):
        b.law(np.full(10, -math.inf))


def test_same_pixels_different_boundaries(alphabet):
    g = alphabet.joint.alphabet.action(4).cells[0]
    b = alphabet.book(Folio((g,)))
    # The literal first rail alone has mass .33, the photograph .3.
    # Their shared visible prefix dominates the unrelated letter.
    law = b.law(raw([0.37, 0.0000001, 0.0000001, 0.0000001, 0.33]), math.log(3 / 7), [1.0, 1.0], [0, 0])
    assert b.receive(b.walk(law)) == 0
    ans = b.walk(law, "mass")
    assert b.receive(ans) == 4
    assert math.exp(ans.steps[0].logp) == pytest.approx(0.63)
    forced = b.walk(law, "mass", lambda p, m: Edge(boundary="picture") if p else None)
    assert b.receive(forced) == alphabet.joint.start
    assert forced.surface.fingerprint == ans.surface.fingerprint and forced.logp == pytest.approx(
        math.log(0.3)
    )
    assert not forced.surface.cells[0].text
    with pytest.raises(ValueError):
        alphabet.book(Folio((g, g)))


def test_actual_rails_join_and_original_keeps_alpha(alphabet):
    A = alphabet.joint.alphabet
    letter = A.spelling.cell("a")
    original = Glyph(32, 32, letter.rgba[:-1] + b"\xfe", text="Y")
    g = Glyph(8, 1, bytes(range(32)), text="A")
    bank = Folio((original, g))
    b = alphabet.book(bank)
    law = b.law(raw([1.0]), 25.0, np.log([0.25, 0.29, 0.46]), [1, 1, 0])
    first = b.walk(law)
    assert b.receive(first) == alphabet.joint.start + 1
    assert first.surface.cells[0].rgba == g.rgba
    assert first.surface.cells[0].text is None
    edit = b.walk(law, visit=lambda p, m: None if p else Edge(cell=original))
    assert b.receive(edit) == alphabet.joint.start
    assert edit.surface.cells[0].rgba == original.rgba
    assert edit.surface.cells[0].text is None
    x, y = (
        b.walk(b.law(np.where(np.arange(10) == i, 1.0, -np.inf), -400.0, [1.0, 2.0], [0, 1]))
        for i in (4, 5)
    )
    assert b.render([x, y, edit, first]).project() == "水\ufffc\ufffc"
    assert len(b.render([x, first, y])) == 4
    assert b.render([x, first, y]).cells[1].rgba == g.rgba
    with pytest.raises(ValueError):
        b.receive(replace(first, boundary="word"))
    other = replace(original, rgba=original.rgba[:-1] + b"\x03")
    with pytest.raises(ValueError, match="Unknown"):
        b.receive(replace(edit, surface=Folio((other,))))


def test_reserved_events_and_visual_role(alphabet):
    from PIL import Image

    role = Glyph.from_image(Image.fromarray(mark(0, True)))
    b = alphabet.book(Folio((role,)))
    for k in (7, 9):
        ans = b.walk(b.law(np.where(np.arange(10) == k, 0.0, -math.inf), -1.0, [0], [0]))
        assert b.receive(ans) == k and not ans.surface
    own = b.walk(b.law(raw([0.3, 0.7]), 5.0, [1.0], [0]))
    assert b.receive(own) == alphabet.joint.start and len(own.surface) == 1


def test_all_word_paths_and_probability_product(alphabet):
    codes = alphabet.joint.alphabet
    rng = np.random.default_rng(7416)
    b = alphabet.book()
    for _ in range(40):
        logits = rng.normal(size=10)
        logits[8] = -math.inf
        law = b.law(logits)
        assert sum(np.exp(law)) == pytest.approx(1.0)
        assert b.receive(b.walk(law)) == int(logits.argmax())
        for i in range(7):
            f = codes.action(i).strip_labels()

            def select(prefix, menu):
                return Edge(f.cells[len(prefix)]) if len(prefix) < len(f) else Edge(boundary="word")

            word = b.walk(law, visit=select)
            assert b.receive(word) == i
            assert word.logp == pytest.approx(law[i], abs=1e-12)
