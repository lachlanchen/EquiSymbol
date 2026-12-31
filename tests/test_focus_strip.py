"""Synthetic transition checks separate from recorded questions."""

from io import BytesIO
from fractions import Fraction
import numpy as np
from PIL import Image
import pytest
from equisymbol import focus_strip as strip
from equisymbol import turn_reader as turn


@pytest.mark.parametrize("bits", [8, 16])
def test_conserved_visible_ink(bits):
    k = (1 << bits) - 1
    for x in (
        [1, 1],
        [2.0, 5.0, 0.0, 4.0],
        [1.0e-313, 0.1, 0.3, 0.6],
        [0.0, 0.0, 1.0],
        np.arange(4096),
    ):
        z = np.asarray(x, dtype=float)
        v = strip.ribbon(z, bits)
        w = strip.resolve(v, len(x), bits)
        with Image.open(BytesIO(v)) as img:
            assert img.size == (len(x), 1)
            ink = k - np.array(img, dtype=np.int64)[0]
        assert np.allclose(ink / k, w, rtol=0, atol=0) and ink.sum() == k
        assert np.max(abs(np.cumsum(ink / k) - np.cumsum(z) / z.sum())) <= (
            0.5 / k + 2e-13
        )
    assert list(strip.ticks([0.5, 0.5], bits)) == [k // 2 + 1, k // 2]


@pytest.mark.parametrize(
    "x", [[1.0, -1.0], [np.inf], [np.nan], [0.0], [], [1.0] * 4097]
)
def test_not_a_law(x):
    with pytest.raises(ValueError):
        strip.ribbon(x)


def test_exact_tiny_weight_changes_the_boundary():
    a = [1.0, 1.0, np.nextafter(0.0, 1.0)]
    assert sum(a) == 2.0 and sum(map(lambda x: Fraction.from_float(float(x)), a)) > 2
    assert strip.ticks(a, 8)[0] == 127


def test_integrity_and_budget():
    from zlib import compress

    f = strip.ribbon([1.0, 2.0, 0.0], 8)
    for v in [
        f[:43] + b"1" + f[44:],
        f + f,
        f[:-1],
        b"not an image",
        strip._header(3, 8)
        + strip._chunk(b"IDAT", compress(b"\x00" * 4))
        + strip._chunk(b"IEND", b""),
        strip._header(3, 8)
        + strip._chunk(b"IDAT", compress(b"\x00" * 10000))
        + strip._chunk(b"IEND", b""),
    ]:
        with pytest.raises(ValueError):
            strip.resolve(v, 3, 8)
    with pytest.raises(ValueError):
        strip.resolve(f, 4, 8)
    with pytest.raises(ValueError):
        strip.resolve(f, 3, 16)


def candidate(rows, p):
    n = sum(len(data) for _, data in rows)
    r = turn.decision(turn.ws.m.windows(n, 128), rows, p)
    return r.left if r.word is None else n + r.word


def test_exact_bank_tie_requires_recovery():
    head = np.zeros(turn.EXTRAS)
    z = np.zeros((3, 4))
    f = np.ones(3) / 3
    z[:, 1] = z[:, 2] = -2
    rows = [(head, z)]
    assert not strip.test_action(rows, f, candidate(rows, f)).clear
    head[1] = 1.0
    assert candidate(rows, f) == 3 and strip.test_action(rows, f, 3).clear
    assert not strip.test_action(rows, f, 4).clear


def test_each_certificate_matches_exact_and_has_no_feedback():
    rng = np.random.default_rng(221)
    proof = 0
    for n in [31, 200, 870, 3072]:
        for trial in range(19):
            rows = []
            for w in turn.ws.m.windows(n, 128):
                h = rng.normal(0, 0.8, turn.EXTRAS)
                z = rng.normal(0, 1.7, (w.stop - w.first, 4))
                z[:, 3] = 0
                z[:, 1] = z[:, 2] + 1.4
                rows.append((h, z))
            exact = turn.softmax(rng.normal(0, 4, n))
            original = candidate(rows, exact)
            for bits in (8, 16):
                q = strip.resolve(strip.ribbon(exact, bits), n, bits)
                i = candidate(rows, q)
                if strip.test_action(rows, q, i, bits=bits).clear:
                    assert original == i
                    proof += 1
                assert np.array_equal(
                    turn.decision(turn.ws.m.windows(n, 128), rows, exact).location,
                    turn.decision(turn.ws.m.windows(n, 128), rows, q).location,
                )
    assert proof > 64
