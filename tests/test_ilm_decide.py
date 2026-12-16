from hashlib import sha256

import numpy as np
import pytest
import torch
from PIL import Image

from equisymbol import decide as d
from radial.stream_folio import Glyph, Folio
from radial.ilm.library import Library


@pytest.fixture(scope="module")
def reader():
    torch.set_num_threads(1)
    return d.load_reader()


def ink(length, offset=0):
    return Folio(
        tuple(
            Glyph.from_image(
                Image.new("L", (13, 17), color=(i * 13 + offset) % 256),
                text=chr(65 + i % 26),
                method="typed",
            )
            for i in range(length)
        )
    )


@torch.inference_mode()
def test_original_pointer_agrees_even_with_padding(reader):
    cases = [ink(k) for k in (1, 3, 25, 26, 105, 256)]
    x, size = d.pixels(cases)
    full = reader.net(x, size, size)
    seen = d.observe(reader, x, size)
    assert torch.equal(d.table(reader, seen), full)
    features = seen.summaries(controls=True)
    for a, b in zip(d.DIMENSIONS, features, strict=True):
        assert b.shape == (len(cases), a) and torch.isfinite(b).all()
    for i, s in enumerate(cases):
        lhs = d.observe(reader, *d.pixels([s])).summaries()
        torch.testing.assert_close(lhs[0], features[-1][i], rtol=2e-4, atol=5e-5)


@torch.inference_mode()
def test_bag_reversal_identity(reader):
    s = ink(27)
    rev = Folio(s.cells[::-1])
    _, bag, full = d.observe(reader, *d.pixels([s, rev])).summaries(controls=True)
    torch.testing.assert_close(bag[0], bag[1], rtol=1e-10, atol=1e-10)
    assert (full[0] - full[1]).abs().max() > 1e-2


def row(intercept):
    return np.r_[np.zeros(d.DIMENSIONS[-1], dtype="<f8"), float(intercept)]


def test_late_readout_same_reference_as_original(reader):
    layer = d.Gate(reader, row(0.1))
    prior = Library(reader, None, model=object())
    for n in (1, 2, 7, 24, 117, 256):
        q = ink(n, offset=4)
        ref = layer.decide(q).request
        assert ref == prior.select(q)
        assert ref == layer.decide(q.strip_labels()).request
        assert ref.question != q and ref.question == q.strip_labels()


def test_threshold_and_overlength(reader):
    for sign in [-1, 0]:
        choice = d.Gate(reader, row(sign)).decide(ink(3))
        assert choice.request is None and choice.score == sign
    layer = d.Gate(reader, row(1))
    assert layer.decide(ink(257)).record()["reason"] == "overlength"
    for a in (Folio(()), "text", []):
        with pytest.raises(ValueError):
            layer.decide(a)
    with pytest.raises(ValueError):
        d.Choice(1, None)
    with pytest.raises(ValueError):
        d.Choice(float("nan"), None)


def test_restore_binds_weights(tmp_path, reader):
    p = tmp_path / "w"
    buf = row(-0.1).astype("<f8").tobytes()
    p.write_bytes(buf)
    pin = sha256(buf).hexdigest()
    assert d.Gate.load(p, pin, reader=reader).decide(ink(12)).score < 0
    p.write_bytes(buf[::-1])
    with pytest.raises(ValueError):
        d.Gate.load(p, pin, reader=reader)
    with pytest.raises(ValueError):
        d.Gate(reader, row(1)[:-1])
    with pytest.raises(ValueError):
        d.Gate(reader, row(np.nan))
