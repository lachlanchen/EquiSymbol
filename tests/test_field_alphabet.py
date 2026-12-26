from dataclasses import replace
import numpy as np
from PIL import Image
import pytest
import torch

from radial.stream_folio import Folio, Glyph
from equisymbol.visual_dialogue import (
    field_alphabet as m,
    page_alphabet as base,
    reading,
    volume,
)


def test_addresses():
    a = volume.Slot(
        "name", "Name", Glyph.from_image(volume.strip("one word")), (), "one word"
    )
    b = volume.Slot(
        "mark", "Mark", Glyph.from_image(Image.new("RGB", (3, 7), "navy")), ()
    )
    c = replace(a, reading="changed source")
    row = volume.Table("A", (a, b))
    bank = m.Bank.open(row)
    assert bank.sources == 1 and sum(bank.available) == 4
    assert not m.Bank.open(volume.Table("B", (c,))).available[m.N]
    for i in (0, 1, m.N, m.END):
        rank, value, payload = bank.transfer(i)
        assert rank == i and reading.opaque(payload) == value
        assert bank.receive(payload) == (i, value)
    assert reading.take(bank.action(m.N)).spelling() == "one word"
    with pytest.raises(ValueError):
        bank.transfer(m.N + 1)
    with pytest.raises(ValueError):
        m.Bank.open(volume.Table("B", (a,))).receive(bank.transfer(1)[-1])


def test_mask():
    x = reading.spelled("x")
    y = reading.spelled("y")
    d = [None] * m.END
    d[0] = x
    d[m.N] = x
    d[m.N + 1] = d[m.N + 2] = y
    assert m.identify(d) == (x,) + tuple([None] * (m.END - 1))
    d[2] = x
    with pytest.raises(ValueError):
        m.identify(d)
    with pytest.raises(ValueError):
        m.identify([Folio(())] * m.END)


def test_lift():
    rng = np.random.default_rng(993)
    for n in range(1, 10):
        u = base.base(rng.normal(size=(9, 32)), n)
        z, f = base.combine(u, rng.normal(size=u.shape))
        assert not f
        v = np.sqrt(2) * z - u
        for pole in (np.zeros(32), rng.normal(size=32)):
            for vv in (v, np.roll(v, 1, axis=0)):
                p = m.lift(u, vv, pole)
                assert m.gram_error(p) < 1e-8
                assert np.max(np.abs((p[:n] + p[n:]) / np.sqrt(2) - u)) < 1e-8
        if n > 1:
            with pytest.raises(ValueError):
                m.lift(u, u, pole)


def test_feedback():
    x = torch.randn(3, 16, 24).bfloat16()
    t = torch.arange(4 * 3 * 16).reshape(4, 3, 16)
    z = torch.randn(3, m.END, 24)
    starts = [9, 7, 4]
    paths = [[0, 2], [0, m.N, 4], []]
    r, s = m.enter(x, t, starts, paths, z)
    for i, q in enumerate(starts):
        x[i, q:] = torch.nan
        t[:, i, q:] = -900
    u, v = m.enter(x, t, starts, paths, z)
    assert torch.equal(r, u) and torch.equal(s, v)
    assert torch.isfinite(r).all()
    assert torch.equal(s[:, 1, 9], s[:, 1, 6] + 3)
    paths[0][0] = m.N
    y, _ = m.enter(x, t, starts, paths, z)
    assert not torch.equal(r[0, 9], y[0, 9])
    assert torch.equal(r[0, 10:], y[0, 10:])
    assert torch.equal(r[1:], y[1:])
