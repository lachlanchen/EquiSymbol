"""Small pictures exercise the full visual model without opening either answer ledger."""

import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol.document_eye import field_sight as m
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import vocabulary, lexicon
from radial.stream_folio import png


def test_shared_branches_and_gradients():
    model = m.Reader()
    pic = torch.randint(0, 256, (4, 96, 144), dtype=torch.uint8)
    out = model.locate(pic)
    assert out.shape == (4, 13, 24, 36)
    loss = out.square().mean()
    for n in (m.STRIP, m.LONG):
        y = model.word(torch.randint(0, 256, (2, 32, n), dtype=torch.uint8))
        assert y.shape == (2, n // 4, 27)
        loss = loss + y.square().mean()
    z = model.date(torch.randint(0, 256, (3, 32, m.STAMP), dtype=torch.uint8))
    assert z.shape == (3, 2, 12)
    loss = loss + z.square().mean()
    loss.backward()
    for k in model.parameters():
        assert k.grad is not None and torch.isfinite(k.grad).all()
    for w in (model.word.matrix, model.date.matrix):
        n = len(w)
        torch.testing.assert_close(w @ w.T, (n * torch.eye(n) - 1) / (n - 1))


def test_stream_and_native_text_are_the_same_visual_request():
    word = "attested"
    marks = m.pages.unwrap(word, 96)
    payload = Carrier.make(lexicon(), marks).payload
    pic = m.question(word)
    x = m.query_strip(pic)
    assert x.shape == (32, m.STRIP) and x.max() > 200
    for value in (list(vocabulary().encode(word)), marks, payload, png(pic)):
        q = m.question(value)
        assert m.pages.identity(q) == m.pages.identity(pic)
        assert np.array_equal(m.query_strip(q), x)
    with pytest.raises(ValueError):
        m.query_strip(Image.new("RGB", (60, 24), "white"))


def test_two_rectangles_are_read_at_the_same_position():
    im = Image.new("L", (251, 93), 225)
    matrix = m.grid(im)
    assert matrix.shape == (96, 256) and matrix.max() == 30
    assert matrix[93:, :].max() == 0 and matrix[:, 251:].max() == 0
    outputs = torch.zeros((13, 24, 64))
    outputs[0].fill_(-10)
    outputs[10].fill_(-10)
    outputs[0, 5, 25] = 9
    outputs[0, 5, 26] = 8
    outputs[0, 11, 38] = 7
    outputs[1].fill_(-1)
    outputs[1, 5, 25] = 2
    top, nextone = m.interpret(outputs, im.size, 17)
    assert top.sheet == 17 and top.head == (10, 10, 105, 34)
    assert top.tag == (116, 11, 141, 33) and nextone.tag is None
    outputs[10, 5, 6] = 8.0
    outputs[10, 14, 7] = 10.0
    assert m.interpret(outputs, im.size, 17)[0].head == (23, 10, 105, 34)
    outputs[5, 5, 25] = float("nan")
    with pytest.raises(ValueError):
        m.interpret(outputs, im.size, 17)


def test_trim_and_blank():
    crop = np.full((28, 131), 255, np.uint8)
    for tag, width in [(True, m.STAMP), (False, m.STRIP)]:
        with pytest.raises(ValueError):
            m.band(crop[0:0], tag)
        assert m.band(crop, tag).sum() == 0
        crop[6:24, 5:38] = 0
        x = m.band(crop, tag)
        assert x.shape == (32, width)
        assert 0 < x.sum() <= 255 * (width - 8) * 25
        assert x.max() == 255
        crop[:] = 255
