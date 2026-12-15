"""Independent constrained solve, coordinate invariants and explicit failure modes."""

from hashlib import sha256
import numpy as np
import pytest
from radial.ilm.palette import solve, simplex, Palette, features, project, D
from radial.stream_folio import Glyph


def data(k=11):
    random = np.random.default_rng(20261230)
    c = random.integers(0, 256, (k, 268), dtype=np.uint8)
    t = np.repeat(c, 4, axis=0)
    a = np.clip(t.astype("i4") + random.integers(-18, 19, t.shape), 0, 255).astype("u1")
    return c, a, np.repeat(np.arange(k), 4)


def test_constraints():
    c, a, i = data()
    w, d = solve(c, a, i)
    x, t, h = features(a), features(c), simplex(len(c))
    kkt = np.block([[x.T @ x + np.eye(D), t.T], [t, np.zeros((len(c), len(c)))]])
    direct = np.linalg.solve(kkt, np.vstack([x.T @ h[i], h]))[:D]
    assert np.max(abs(w - direct)) < 1e-10
    np.testing.assert_allclose(t @ w, h, atol=1e-10)
    np.testing.assert_allclose(h @ h.T, np.eye(len(c)) - 1 / len(c), atol=1e-12)
    assert d["parameters"] == 2580
    assert np.array_equal(project(c, w), np.arange(len(c)))


def test_roundtrip(tmp_path):
    c, a, i = data()
    w, _ = solve(c, a, i)
    m = Palette.quantize(c, w)
    raw = m.pack()
    assert len(raw) == 10 + len(c) * 266 + (D + 4) * (len(c) - 1)
    f = tmp_path / "model.eqp"
    f.write_bytes(raw)
    assert Palette.load(f, sha256(raw).hexdigest()).pack() == raw
    with pytest.raises(ValueError):
        Palette.load(f, "bad")
    with pytest.raises(ValueError):
        Palette.unpack(raw[:-1])
    with pytest.raises(ValueError):
        Palette.unpack(raw + b"\0")
    with pytest.raises(ValueError):
        Palette.unpack(raw[: 10 + len(c) * 266] + bytes((len(c) - 1) * D) + raw[-4 * (len(c) - 1) :])
    with pytest.raises(ValueError):
        m.centers[:] = 0


def test_physical():
    c, a, i = data()
    w, _ = solve(c, a, i)
    m = Palette.quantize(c, w)
    p = a.copy().reshape(4, -1, 268)
    p[0, 0, :256] = 0
    keep = p.copy()
    for how in ("raw", "nearest", "align"):
        y = m.transform(p, how)
        assert np.array_equal(p, keep)
        assert np.array_equal(y[0, 0], p[0, 0])
        assert np.array_equal(y[:, :, -2:], p[:, :, -2:])
        assert np.array_equal(m.transform(c, how), c)
        assert np.array_equal(m.transform(y, how), y)
    with pytest.raises(ValueError):
        m.transform(p, "labels")
    with pytest.raises(ValueError):
        m.transform(p.astype("f8"))


def test_alias():
    c, a, i = data()
    c[1, :256] = c[0, :256]
    c[1, 258] = c[0, 258]
    with pytest.raises(ValueError, match="Dependent"):
        solve(c, a, i)


def test_false_projection():
    # An unknown mark still gets a known class. Exact anchor preservation
    # does not protect a novel answer from substitution.
    c, a, i = data()
    m = Palette.quantize(c, solve(c, a, i)[0])
    unseen = np.full_like(c[:1], 200)
    out = m.transform(unseen)
    assert not np.array_equal(unseen, out)
    assert any(np.array_equal(out[0, :266], v[:266]) for v in c)
    assert project(c, np.zeros_like(m.matrix())).tolist() == [0] * len(c)


def test_unlabelled_pair_order():
    a, b = [
        Glyph(8, 8, np.repeat(np.eye(8, dtype="u1")[:, :, None] * v, 4, axis=2).tobytes())
        for v in (125, 155)
    ]
    # Different colour alone can collapse under contrast normalization.
    b = Glyph(8, 8, np.flip(np.frombuffer(b.rgba, "u1").reshape(8, 8, 4), axis=1).tobytes())
    palette, _ = Palette.train([(a, [a, b]), (b, [b, a])])
    reversed_, _ = Palette.train([(b, [b, a]), (a, [a, b])])
    assert palette.pack() == reversed_.pack()
