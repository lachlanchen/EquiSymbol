from dataclasses import replace
import torch
import numpy as np
import pytest

from radial import stream_scroll_reader as sr
from radial.stream_folio import Folio, Glyph
from radial.stream_shaping import Shaper


@pytest.fixture(scope="module")
def engine():
    torch.manual_seed(1257)
    return sr.Scroll(sr.Reader(sr.Selector("shift").eval().requires_grad_(False), compiled=False))


def forms(a, b):
    rng = np.random.default_rng(42)
    shapes = tuple(Glyph(13, 15, rng.bytes(13 * 15 * 4)) for i in range(19))

    def ink(k):
        return Folio(tuple(shapes[j] for j in rng.integers(len(shapes), size=k)))

    return ink(a), ink(b)


@pytest.mark.parametrize("q,n", [(1, 1), (15, 49), (28, 376), (23, 936), (64, 896)])
@torch.inference_mode()
def test_global_field_matches_trained_forward(engine, q, n):
    query, page = forms(q, n)
    ref = engine.reader.observe([(query, page)])
    extended = sr.extended_view(engine.reader, query, page.cells)
    assert all(
        (a is None and b is None) or torch.equal(a, b)
        for a, b in zip(ref.page, extended.page, strict=True)
    )
    assert torch.equal(ref.bank, extended.bank)
    for erase in (True, False):
        source = sr.Input(sr.blank_question(ref.page), ref.bank) if erase else ref
        y = engine.reader.layer(source.page, source.bank).reshape(-1, 96)[q:].numpy()
        result = sr.global_band(engine.reader.layer, source, q)
        np.testing.assert_array_equal(y, result)
        outputs, diag = engine.predict(query, page, erased=erase)
        assert len(set(outputs.values())) == 1 and diag.windows == 1
        assert outputs["global"].score == np.max(result)
        if not erase:
            (orig,) = engine.reader.predict([(query, page)])
            assert orig.visual == outputs["global"].visual and orig.left == outputs["global"].left


def test_first_beyond_training_and_global_length(engine):
    q, p = forms(20, 2049)
    view = sr.extended_view(engine.reader, q, p.cells)
    assert all(view.page.layout[0, len(q) :, 6] == 255)
    obs = []
    out, meta = engine.predict(q, p, record=lambda t, a, m: obs.append((t, a, m.copy())))
    assert len(obs) == meta.windows + 1 and obs[-1][2].shape == (2049, 96)
    assert all(np.isfinite(y.score) for y in out.values())
    # The aligned reader never needs the extra whole-field pass.
    assert engine.select(q, p) == out["aligned"]
    for y in out.values():
        packet, errors = sr.Address.receive(y.packet)
        assert packet.left == y.left and not any(errors)
        assert p.take(range(y.left, y.right)) == y.visual
    # Neither sidecar readings nor a caller's transliteration may affect the output.
    swapped = Folio(tuple(replace(g, text="K", suggested="風", confidence=1.0) for g in p.cells))
    assert engine.predict(q, swapped) == (out, meta)


def test_asymmetric_whole_scores_and_special_width(engine):
    artist = Shaper()
    q = artist("A 符號").cells
    p = artist("無序的/ ordered 012\n" * 78).cells
    assert len(q) + len(p) > 960
    reply, _ = engine.predict(q, p, ("prefix", "global"), erased=True)
    assert set(reply) == {"prefix", "global"}
    assert reply["prefix"].right <= 960 - len(q)
    with pytest.raises(ValueError):
        engine.select(q, p, "arbitrary")
    with pytest.raises(ValueError):
        engine.select(q, p.cells * 15, "global")
