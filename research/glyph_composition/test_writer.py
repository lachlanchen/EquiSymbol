"""Transport, lossless response replay and an anonymous strip with no text label."""

import hashlib
import numpy as np
import pytest
import torch
from safetensors.torch import save

from equisymbol.strip_writer import Glyph, Folio, Writer, Composer, Choice, Response, replay
from radial.ilm.library import Collection
from radial.stream_unlabelled_reader import camera
from radial.stream_selection_base import lexicon


def cell(n, text=None):
    return Glyph(2, 3, bytes([n, 17, 11, 122]) * 6, text=text)


def test_original_rows():
    x = Folio((cell(9, "A"), cell(91, "B"), cell(7)))
    g = (cell(94), cell(96), cell(98))
    a = [
        Choice("copy", 1, 2, 0.36, 1),
        Choice("literal", 0, 1, 0.91, 1),
        Choice("copy", 2, 1, 0.49, 1),
        Choice("stop", -1, 0, 0.62, 1),
    ]
    result, end = replay(x, g, a)
    assert end == "eos"
    assert result == Folio((cell(91), cell(7), cell(94), cell(7)))
    desc = Response(result, end, tuple(a)).display(lexicon()[1])
    assert len(desc["images"]) == 4 and desc["images"][1] == desc["images"][3]
    assert desc["raw"] == "\ufffc" * 4
    assert Folio.join(list(result.pages())) == result
    with pytest.raises(ValueError):
        replay(x, g, a[:-1])
    with pytest.raises(ValueError):
        replay(x, g, a + a)
    with pytest.raises(ValueError):
        replay(x, g, [Choice("copy", 2, 2, 0.36, 1), a[-1]])


def test_input_and_action_caps():
    opening = Folio((cell(9),) * 4096)
    tile = Choice("copy", 2, 1, 0.36, 1)
    assert replay(opening, (), [tile] * 64) == (Folio((cell(9),) * 64), "cap")
    assert replay(opening, (), [Choice("copy", 0, 4096, 0.3, 1), tile]) == (opening, "output_limit")
    assert replay(Folio(opening.cells + (cell(7),)), (), []) == (Folio(()), "input_limit")
    with pytest.raises(ValueError):
        replay(opening, (), [tile] * 65)


def test_read_packet(tmp_path):
    x = Folio((cell(27), cell(90), cell(113)))
    with torch.no_grad():
        net = Composer().requires_grad_(False).eval()
        for p in net.parameters():
            p.zero_()
        net.gate.bias[1] = 20.0
        state = save(net.state_dict())
    path = tmp_path / "w"
    path.write_bytes(state)
    literal = tmp_path / "l.npy"
    np.save(literal, (np.arange(3072, dtype=np.int32).reshape(3, 32, 32) // 13).astype(np.uint8))
    cam = camera()
    a = (path, hashlib.sha256(state).hexdigest())
    b = (literal, hashlib.sha256(literal.read_bytes()).hexdigest())
    applied = Writer.load(weights=a, literals=b, eye=cam)
    sample = Folio((cell(90, "X"), cell(27, "b"), cell(27, "e")))
    a, b, c, d = list(applied.replies([x, sample, Folio(()), sample.strip_labels()]))
    assert a.ink.cells == (cell(27),) * 64 and b.stop == a.stop == "cap"
    assert b.ink == d.ink == Folio((cell(27),) * 64)
    assert b.actions[0].alternatives == 2 and b.actions[0].start == 1
    assert applied.write(sample, combine=False).ink == Folio((cell(90),) * 64)
    assert c.stop == "input_limit"
    assert Collection([(sample, x)])(sample.strip_labels()).page == x


def test_unknown_positions():
    class Vocabulary:
        @staticmethod
        def known(v):
            return "a" if v == cell(5) else None

    ink = Folio((cell(33), cell(5), cell(33), cell(9)))
    view = Response(ink, "eos", ()).display(Vocabulary())
    assert view["positions"] == [0, 2, 3]
    assert view["raw"] == "\ufffca\ufffc\ufffc"
    assert view["images"][0] == view["images"][1] != view["images"][2]
