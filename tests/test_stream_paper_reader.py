"""Whole pages, explicitly wrong camera readings and the unchanged original-selection path."""

from __future__ import annotations
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
import torch

from radial.stream_folio import Glyph, Folio
from radial.stream_selection_base import lexicon
from radial.stream_selection_input import spelling
from radial.stream_visual_selection import Selector, WIDTH
from radial import stream_paper_reader as paper
from research.prepare_stream_paper_questions import Printer, editions


@pytest.fixture(scope="module")
def data():
    torch.manual_seed(5100)
    codec, joint = lexicon()
    return joint, spelling(codec), Selector("joint").eval()


def cuts():
    cells = []
    for i, c in enumerate(("D", "D", None)):
        cells.append(
            Glyph.from_image(
                Image.new("RGBA", (7, 8), (i * 70, 18, 98, 255)),
                suggested=c,
                box=(i * 7, 0, (i + 1) * 7, 8),
                method="ink",
            )
        )
    return Folio(tuple(cells))


def test_modality_holds_language_and_uses_original_ink(data):
    joint, align, layer = data
    q = joint.alphabet.spelling.render(b"D?")
    x = cuts()
    parts = paper.provisional(joint, x)
    assert parts.project() == "DD\ufffc" and parts.cells[2] == x.cells[2]
    plain, a, _ = paper.signals(joint, align, q, x, "original", "cpu")
    called, b, _ = paper.signals(joint, align, q, x, "reading", "cpu")
    both, c, raw = paper.signals(joint, align, q, x, "dual", "cpu")
    assert torch.equal(called.words, both.words) and torch.equal(called.view, both.view)
    assert not torch.equal(plain.words, both.words)
    assert torch.equal(a[plain.view[..., 0]], c[raw])
    assert not torch.equal(c[raw], b[called.view[..., 0]])
    features = torch.randn(1, called.words.shape[1], WIDTH * 3)
    logits = layer(called, b, features)
    assert torch.equal(logits, layer(both, c, features, ink_indices=both.view[:, :, 0]))
    assert not torch.equal(logits, layer(both, c, features, ink_indices=raw))
    with pytest.raises(ValueError):
        layer(both, c, features, suppress=True, ink_indices=raw)
    with pytest.raises(ValueError):
        layer(both, c, features, ink_indices=raw[:, :-1])


def test_raw_transport_and_reading(data, monkeypatch):
    joint, align, layer = data
    q = joint.alphabet.spelling.render(b"D?")
    x = cuts().take([0])
    core = SimpleNamespace(layer=layer, net=None, table=None, device="cpu")
    r = SimpleNamespace(core=core, joint=joint, align=align, arm="joint")
    monkeypatch.setattr(
        paper, "backbone_features", lambda net, table, b: torch.zeros(1, b.words.size(1), WIDTH * 3)
    )
    for tag in paper.VIEWS:
        for pool in (False, True):
            y, detail = paper.answer(r, q, x, tag, pool=pool)
            assert y.visual.fingerprint == x.fingerprint and y.visual.project() == "\ufffc"
            assert bool(detail) == pool


def test_metadata_is_not_an_identity(data):
    joint, _, _ = data
    x = Glyph.from_image(Image.new("RGBA", (21, 18), (45, 24, 1, 55)), text="A", suggested="D")
    assert paper.provisional(joint, Folio((x,))).cells[0] is x
    assert joint.known(x) is None


def test_rendering():
    t = "部位外观 · pictograms! 田\n This has spaced letters." * 5
    printer = Printer()
    ink, locations, owners, n = printer.paint(t)
    assert n > 1 and set(owners) == {i for i, c in enumerate(t) if not c.isspace()}
    assert np.all(ink.ravel()[locations] < 255)
    a, b = editions(ink)
    assert a != b and editions(ink) == (a, b)
    assert np.array_equal(np.array(Image.open(BytesIO(a))), ink)
    assert Image.open(BytesIO(b)).size == ink.shape[::-1]
