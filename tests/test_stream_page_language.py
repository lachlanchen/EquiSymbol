"""Pixel-first partner path and request composition, including exact ties."""

from itertools import product
from types import SimpleNamespace
from io import BytesIO
from threading import RLock
import numpy as np
from PIL import Image
import torch
import pytest

from radial.stream_actions import Alphabet, Spellings
from radial.stream_folio import Folio
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_visible_law import Index
from radial.stream_page_language import inputs, maximum_path, measured_path, PageLanguage
from radial.stream_partner import Plane


@pytest.fixture(scope="module")
def book():
    words = (b"bat", b"ba", b"bar", b"b", b"a", b"\xe6", b"\xb0\xb4")
    return Index(Joint(Alphabet(Spellings(Tiles.load()), words, None)), (9, 7)).book()


def test_all_maximum_sets(book):
    stats = {}
    for vec in product((0.0, 1.0), repeat=book.index.count):
        a = np.r_[vec[:8], -np.inf, vec[-1]]
        m = measured_path(book, book.law(a), stats)
        assert book.receive(m) == int(a.argmax())
        assert all(c.text is None for c in m.surface.cells)
    assert stats["steps"] == 512 and 0 < stats["fast"] and 0 < stats["menu"]


def test_prefix_ties_are_not_sums(book):
    law = book.law(np.r_[np.log([0.20, 0.20, 0.20, 0.10, 0.30]), [-np.inf] * 5])
    path = maximum_path(book, law)
    assert book.receive(path) == 4 and book.receive(book.walk(law, "mass")) != 4
    with pytest.raises(ValueError):
        maximum_path(book, law[:-1])
    with pytest.raises(ValueError):
        maximum_path(book, np.full_like(law, -np.inf))
    with pytest.raises(ValueError):
        maximum_path(book.index.book(Folio((path.surface.cells[0],))), law)


def test_visual_question_and_history():
    im = Image.new("RGB", (480, 90), "navy")
    f = BytesIO()
    im.save(f, "PNG")
    p = SimpleNamespace(make=lambda parts, history: (parts, history))
    ask, history = inputs(p, "which?", f.getvalue(), history=(("q", "a"),))
    assert isinstance(ask[0], Plane) and ask[1] == "which?" and history == (("q", "a"),)
    assert ask[0].image.getpixel((0, 0)) == (0, 0, 128)
    assert inputs(p, "text?") == (["text?"], ())
    with pytest.raises(ValueError):
        inputs(p, "  ")


def test_delimiters_precede_feedback(book, monkeypatch):
    import radial.stream_page_language as g

    monkeypatch.setattr(g, "STOPS", (9, 7))
    monkeypatch.setattr(g, "OPEN", 8)
    monkeypatch.setattr(g, "CLOSE", 9)
    emitted = []
    got = []

    def show(i, mark):
        assert i == len(got) == len(emitted)
        emitted.append(mark)

    receive = book.receive

    def observe(m):
        assert m is emitted[len(got)]
        got.append(receive(m))
        return got[-1]

    monkeypatch.setattr(book, "receive", observe)

    def net(**kw):
        pos = kw["cache_position"][-1].item()
        k = [5, 6, 7][pos]
        assert pos == 0 or kw["input_ids"][0, 0].item() == got[-1]
        a = torch.zeros(1, 1, 10)
        a[0, 0, k] = 5
        a[0, 0, 8] = 9
        return SimpleNamespace(last_hidden_state=a, past_key_values=object())

    p = SimpleNamespace(
        net=SimpleNamespace(model=net, lm_head=lambda x: x),
        guard=RLock(),
        _inputs=lambda q: dict(
            input_ids=torch.tensor([[2]]),
            attention_mask=torch.ones(1, 1),
            cache_position=torch.zeros(1, dtype=torch.long),
        ),
    )
    m = PageLanguage.__new__(PageLanguage)
    m.partner, m.book = p, book
    q = SimpleNamespace(ids=(2,))
    for full, steps, text, status in [
        (False, 1, None, "cap"),
        (True, 2, "水", "cap"),
        (False, 7, "水", "eos"),
    ]:
        got.clear()
        emitted.clear()
        reply = m.generate(q, limit=steps, show=show, exhaustive=full)
        assert reply.text == text and reply.stop == status
        assert reply.feedback == (5, 6, 7)[:steps]
        assert all(c.text is None for v in emitted for c in v.surface.cells)
    assert emitted[-1].boundary == "stop"
