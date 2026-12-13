"""Recover decision boundaries from the public API's original pixel strips."""

from copy import deepcopy
from pathlib import Path

import torch
import pytest

from radial.stream_actions import Alphabet, Spellings
from radial.stream_raster import Tiles
from radial.stream_codec import END, StreamCodec, V
from radial.stream_folio import Glyph, Folio
from radial.stream_local_words import realize
from radial.stream_tape import Joint
from radial.stream_interleaved import Scores
from radial.stream_visible_law import Index
from radial.stream_visible_decode import Pen, Reply, original_at
from research.emit_stream_visible import save_physical, previous, pins
from research.check_stream_visible_replies import inspect


def test_physical_readback_with_split_bytes_and_condition(tmp_path):
    assert pins()
    a = Alphabet.native(
        Spellings(Tiles.load()), StreamCodec.load(Path("models/glyph-stream/bytes.json"))
    )
    j = Joint(a)
    bank = Folio((Glyph(3, 1, bytes(range(12))), Glyph(2, 2, b"\x01\x89\x80\xff" * 4)))
    index = Index(j, (END,))
    b = index.book(bank)
    pen = Pen(b, visit=original_at(0, bank.cells[-1]))
    word_scores = torch.full((1, END + 1), -10.0)
    step = Scores(word_scores, torch.tensor([1.0]), torch.tensor([[3.0, -1.0]]), torch.tensor([[0, 1]]))
    pen.choose(step)
    assert pen.feedback == [V + 1]
    for code in [*[a.lookup[bytes([k])] for k in "山".encode()], END]:
        word_scores.fill_(-10.0)
        word_scores[0, code] = 20.0
        step.gate.fill_(-9.0)
        pen.choose(step)
    res = realize(j, bank, pen.feedback)
    pen.verify(res)
    response = Reply(res, (), bank, tuple(pen.ink), "fixture")
    assert len(response.visual) == 2
    info = save_physical(tmp_path, "fixture", response, previous.exported(j, bank, response))
    item = dict(
        actions=pen.feedback,
        files=info,
        copies=res.addresses,
        trace=response.certificate(),
        policy="edit",
    )
    got = inspect(tmp_path, item, "native", bank, j)
    assert got["drawings"] == 1 and got["spellings"] == 3 and got["end"] == 1
    bad = deepcopy(item)
    bad["trace"][0]["branches"][0]["label"] = "missing"
    with pytest.raises(AssertionError):
        inspect(tmp_path, bad, "native", bank, j)
