"""A returned ink strip is the predicted address, without text reconstruction."""

from types import SimpleNamespace
import math
import pytest
import torch
from PIL import Image
from equisymbol.paired_stream import PairedStrip
from equisymbol.reading_marks import field, selector
from radial.stream_folio import Folio, Glyph


def make(n):
    x = Folio(
        tuple(Glyph.from_image(Image.new("L", (32, 32), 20 * i + 3)) for i in range(n))
    )
    return PairedStrip(x, Folio(x.cells[::-1]))


def test_address_traces_both_images(monkeypatch):
    monkeypatch.setattr(field, "name", lambda *args: None)
    page = make(3)
    row = SimpleNamespace(p=len(page), q=13, words=[1, 2], unknown=[1, 2, 3])
    score = torch.full((16, 96), -torch.inf)
    for i in range(3):
        score[13 + i, : 3 - i] = 0
    score[13, 1] = 2
    score[14, 0] = 2
    out = selector.select(page, score, row)
    assert out.strip == page.select(0, 2) and out.text == "\ufffc\ufffc"
    assert out.margin == 0 and out.unassigned == 3
    assert out.log_mass == pytest.approx(2 - math.log(4 + 2 * math.exp(2)))
    score[15, 0] = float("nan")
    with pytest.raises(ValueError):
        selector.select(page, score, row)


def test_only_one_candidate(monkeypatch):
    monkeypatch.setattr(field, "name", lambda *args: None)
    score = torch.full((2, 96), -torch.inf)
    score[1, 0] = 0
    row = SimpleNamespace(p=1, q=1, words=[0], unknown=[1])
    out = selector.select(make(1), score, row)
    assert out.log_mass == 0 and out.margin is None and out.start == 0 and out.stop == 1
