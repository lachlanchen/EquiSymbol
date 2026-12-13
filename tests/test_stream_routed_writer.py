"""Queries may refer to repetitions or code-free glyphs of any size."""

import pytest
import torch
from PIL import Image
from radial.stream_folio import Glyph, Folio
from radial.stream_local_words import Bound, V
from radial.stream_match_aligned import prompt
from radial.stream_match_router import Router
from radial.stream_routed_writer import evidence, optical, RoutedWriter


def sample(times=3):
    # Two distinct drawings, then an exact repeated first drawing
    left = torch.eye(2, 512)
    right = torch.eye(2, 142)
    row = Bound((1, 5, V, V + 1, V, 5)[: times + 2], (), (0, 1))
    return prompt([row], "cpu", left, right, Router().eval()).occurrences


def test_echo():
    r = evidence(sample())
    assert len(r) == 3 and r[0]["no_match"] == 1
    assert r[1]["strongest"] is None
    assert r[2]["strongest"] == 0 and r[2]["probability"] > 0.999
    assert all(0.01 <= x["brush"] <= 0.99 for x in r)


def test_future():
    mem = sample()
    a = evidence(mem)
    mem.objects[0, 2] = 1
    b = evidence(mem)
    assert a[:2] == b[:2] and b[2]["strongest"] == 1


def test_blank():
    m = sample()
    m.features.zero_()
    m.coordinates.zero_()
    assert all(r["no_match"] == 1 and r["strongest"] is None for r in evidence(m))


def test_tiny_ink_is_carried():
    g = Glyph.from_image(Image.new("RGBA", (1, 1), "#070911"))
    f = Folio((g,))
    b = optical(lambda x: x, f, "cpu")
    assert b.shape == (1, 48, 48) and not b.any()
    assert f.cells[0].digest == g.digest


def test_only_recognized_adapter():
    with pytest.raises(ValueError):
        RoutedWriter.attach(None, {}, "bad")
