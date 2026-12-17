"""Dense vs incremental attention at every possible time step."""

from dataclasses import replace

import pytest
import torch
from equisymbol import glyph_composition as g
from equisymbol.strip_memory import Decoder, Incremental
from equisymbol.strip_writer import Writer
from equisymbol.measured_ink import OPTICAL
from equisymbol.visual_cache import Table, identity
from equisymbol.context_reader import optical
from radial.stream_unlabelled_reader import camera
from radial.stream_folio import Folio, Glyph
from .test_writer import cell


@torch.inference_mode()
def test_scores():
    torch.manual_seed(309)
    model = g.Composer().eval().requires_grad_(False)
    fast = Decoder(model)
    b = 3
    obs = torch.randn(b, 196, 384)
    lengths = torch.tensor([1, 93, 196])
    source = model.encode(obs, lengths)
    state = fast.encode(obs, lengths)
    marks = torch.randn(b, 63, g.SAMPLES, 384)
    widths = torch.randint(1, 197, (b, 63))
    for step in range(g.STEPS):
        part = marks[:, :step], widths[:, :step]
        reference = model.decode(source, model.visible(*part), last=True)
        visible = fast.visible(*part)
        if step:
            with pytest.raises(ValueError):
                fast.decode(state, visible._replace(number=step - 1), last=True)
        result = fast.decode(state, visible, last=True)
        for a, other in zip(reference, result, strict=True):
            assert (a - other).abs().max().item() < 1e-5
    with pytest.raises(ValueError):
        fast.decode(state, visible._replace(number=g.STEPS), last=True)
    assert sum(v.numel() for v in fast.parameters()) == sum(v.numel() for v in model.parameters())


def test_mutable_model():
    with pytest.raises(ValueError):
        Decoder(g.Composer().eval())


@torch.inference_mode()
def test_real_camera_different_marks_and_eos():
    eye = camera()
    p = cell(81)
    q = cell(236)
    bank = Table((p,), optical(eye, [p]), {identity(p): 0}, OPTICAL)
    # Two uniform swatches collapse to blank after background removal.
    # Only the literal pixels can be used as identity. A stroke remains distinct.
    black, white = bytes([0, 0, 0, 255]), bytes([255] * 4)
    stroke = Glyph(
        20, 20, b"".join(black if abs(i - j) < 2 else white for i in range(20) for j in range(20))
    )
    direct = optical(eye, [p, q, stroke])
    reused, miss = bank.lookup(eye, [p, q, stroke])
    assert p != q and miss == 2 and torch.allclose(direct, reused, atol=0.001, rtol=0)
    assert torch.equal(direct[0], direct[1]) and not torch.equal(reused[0], reused[2])
    first = Folio((q, p, q))
    second = Folio((p, p, q, p, cell(90)))
    vocab = [cell(93), cell(94), cell(95)]
    net = g.Composer().eval().requires_grad_(False)
    for v in net.parameters():
        v.zero_()
    slow = Writer(net, eye, vocab)
    quick = Incremental(slow, bank)
    with pytest.raises(ValueError):
        Incremental(slow, replace(bank, signature="not the camera"))
    for winner, stop in ((1, "cap"), (0, "eos")):
        net.gate.bias.zero_()
        net.gate.bias[winner] = 17.0
        a = [first, second, Folio(())]
        old, new = list(slow.replies(a)), list(quick.replies(a))
        assert old == new and all(r.stop == stop for r in new[:2])
        assert new[2].stop == "input_limit"
        if winner:
            assert new[0].actions[0].alternatives == 2 and new[0].actions[0].start == 0
            assert new[1].actions[0].alternatives == 3
            assert new[0].ink.cells == (q,) * 64
