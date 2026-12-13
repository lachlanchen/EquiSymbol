"""Independent exact-mass fixtures, including physical aliases and lossy shortcuts."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
from types import SimpleNamespace
from PIL import Image
import numpy as np
import pytest
import torch

from radial.stream_folio import Folio, Glyph
from radial.stream_interval_mass import UNIT, decode, integer
from radial.stream_selection_base import Core, Selector, lexicon
from radial.stream_visual_answer import Reader
from research.check_stream_interval_mass import full
from research.compare_stream_interval_mass import paired


def page(v):
    return tuple(SimpleNamespace(width=1, height=1, rgba=bytes([0, 0, 0, ord(c)])) for c in v)


def law(p):
    result = np.zeros((len(p), 96), dtype="<f4")
    result[:, 0] = p
    return result


def agree(cells, v, p):
    fast = decode(cells, v, p)
    slow = full(cells, v, p)
    assert fast.locations == slow["locations"]
    assert fast.mass == slow["mass"] and fast.index == slow["index"]
    assert fast.winner_address == tuple(slow["leaders"])
    return fast


def test_recover_the_ignored_small_vote():
    x = agree(page("XXYYW"), law([0.16, 0.10, 0.3, 0.1, 0.34]), 384)
    assert x.index == 192 and x.seeds == 2 and x.additions == 3 and x.alternate == 1
    assert x.mass == int((Fraction(float(np.float32(0.30))) + Fraction(float(np.float32(0.10)))) * UNIT)


def test_overlap_and_subnormal():
    a = law([0, 0, 0.5])
    a[:2, 1] = 0.25
    # Two overlapping copies of XX are supported. The primary X wins the tie.
    assert agree(page("XXX"), a, 192).winner_address == (1, 192)
    # A subnormal in a non-overlapping occurrence changes the exact group order.
    b = law([0.25, 0.25, 0, 0.5])
    b[2, 0] = np.nextafter(np.float32(0), np.float32(1))
    c = agree(page("XXXZ"), b, 288)
    assert c.index == 0 and c.mass == UNIT // 2 + 1 and c.winner_address == (0,)
    assert integer(0) == 0 and integer(1) == 1


def test_images_are_not_text_keys():
    g = Glyph.from_image(Image.new("RGBA", (3, 4), (14, 27, 2, 0)), text="B")
    c = replace(g, text="В")
    t = replace(g, width=4, height=3)
    assert agree([g, c, t], law([0.26, 0.26, 0.48]), 192).index == 0
    d = replace(g, rgba=bytes([1]) + g.rgba[1:])
    assert agree([g, d, t], law([0.26, 0.26, 0.48]), 192).index == 192


def test_exhaustive_binary_and_ties():
    rng = np.random.default_rng(849103)
    count = 0
    for n in range(1, 8):
        for letters in product("xy", repeat=n):
            v = law([0.0] * n)
            for i in range(n):
                v[i, : n - i] = rng.integers(1, 5, n - i)
            v /= 32
            # Deliberately pick the last argmax to cover primary preference.
            agree(page(letters), v, int(np.flatnonzero(v == v.max())[-1]))
            count += 1
    assert count == 254
    expected = agree(page("XXYYZ"), law([0.203125, 0.203125, 0.15625, 0.25, 0.1875]), 288)
    assert expected.index == 288 and expected.winner_address == (0, 288)
    expected = agree(page("XXYYZ"), law([0.1875, 0.1875, 0.15625, 0.21875, 0.25]), 384)
    assert expected.index == 288 and expected.winner_address == (0, 288)


def test_bad_shape_and_beyond_end():
    for v in (-1.0, float("inf"), float("nan"), 0.01):
        x = law([0.8, 0.2])
        x[1, 1] = v
        with pytest.raises(ValueError):
            decode(page("AB"), x, 0)
    with pytest.raises(ValueError):
        decode(page("AB"), law([0.2, 0.8]), 0)


def test_reader_integration():
    torch.manual_seed(91)
    codec, table = lexicon()
    model = Reader(Core(Selector("optical").eval()), codec, table)
    q = model.receive("Which?")
    ink = Glyph.from_image(Image.new("RGBA", (4, 4), (17, 80, 0, 90)))
    x = Folio((ink, ink, ink))
    captured = []
    reply = model.many([(q, x)], observe=captured.append)[0]
    actual, check = model.pooled(q, x)
    p = captured[0].view(-1, 96)[len(q) : len(q) + len(x)].numpy()
    assert check["index"] == full(x.cells, p, reply.left * 96 + len(reply.visual) - 1)["index"]
    assert actual.score == int(check["numerator"]) / UNIT and not actual.next_score
    assert all(c.rgba == ink.rgba for c in actual.visual.cells)
    y, _ = model.pooled(x)
    assert y.visual.cells[0].rgba == ink.rgba


def test_measure_changes_by_pair():
    data = [
        dict(doc=i, h=(new, old))
        for i, new, old in [(0, 1, 1), (0, 0, 1), (2, 1, 0), (2, 1, 1), (3, 0, 1), (3, 1, 0)]
    ]
    x = paired(data, lambda r: r["h"])
    assert x["records"] == 3 and x["both_or_all"]["gains"] == x["both_or_all"]["losses"] == 1
    assert x["gains"] == x["losses"] == 2
    assert x["mean"]["delta"] == 0
