from __future__ import annotations
import numpy as np
import pytest
from radial import stream_scroll as s


def test_radix_wire_balanced_and_corrects():
    rng = np.random.default_rng(1517)
    for k in [0, 63, 64, 1023, 1024, 4096, 9511, 2**14, 2**16, s.EXTENT - 96, s.EXTENT - 1]:
        for length in [1, min(96, s.EXTENT - k)]:
            a = s.Address(k, length)
            b = a.pack()
            assert len(b) == 80 and s.Address.receive(b) == (a, (0, 0, 0, 0))
            bits = np.unpackbits(np.frombuffer(b, np.uint8))
            p = 0
            for d in s.RADIX:
                assert bits[p : p + 2 * d].sum() == d
                bits[p + rng.choice(2 * d, d // 2 - 1, replace=False)] ^= 1
                p += 2 * d
            assert s.Address.receive(np.packbits(bits).tobytes()) == (a, (31, 31, 31, 63))
    with pytest.raises(ValueError):
        s.Address(s.EXTENT - 1, 2)
    with pytest.raises(ValueError):
        s.Address(0, 97)
    with pytest.raises(ValueError):
        s.Address(True, 1)
    with pytest.raises(ValueError):
        s.Address.receive(b"")
    with pytest.raises(ValueError):
        s.Address.receive(bytes(80))


def test_full_width_and_alignment():
    for q in [1, 17, 60, 115, 233, 490, 575, 576]:
        c = s.CAPACITY - q
        for n in [
            1,
            2,
            95,
            96,
            c,
            c + 1,
            c + 2,
            c + 3,
            c + 4,
            c + 5,
            c * 2 - 192,
            3 * c,
            9511,
            s.EXTENT,
        ]:
            pairs = s.windows(q, n)
            assert pairs[0][0] == 0 and pairs[-1][1] == n
            assert all(a % 4 == 0 and 0 < b - a <= c for a, b in pairs)
            assert all(a < d and d <= b - 192 and b < e for (a, b), (d, e) in zip(pairs, pairs[1:]))
            # Every start, with its longest possible answer, is covered.
            firsts = np.array([a for a, _ in pairs])
            ends = np.array([b for _, b in pairs])
            x = np.arange(n)
            assert (ends[np.searchsorted(firsts, x, side="right") - 1] >= np.minimum(x + 96, n)).all()
    for q, n in [(577, 384), (0, 1), (959, 2), (1, s.EXTENT + 1), (1, 0)]:
        with pytest.raises(ValueError):
            s.windows(q, n)


def literal(q, n, bands):
    loc = {}
    offset = 0.0
    previous = None
    for h, ((a, b), values) in enumerate(zip(s.windows(q, n), bands, strict=True)):
        here = {(i, k): values[i - a, k] for i in range(a, b) for k in range(min(96, b - i))}
        mass = np.logaddexp.reduce(list(here.values()))
        if previous is not None:
            offset += np.mean([here[x] - previous[x] for x in here if x in previous])
        previous = here
        for key, v in here.items():
            loc.setdefault(key, []).append((v, v - mass, v - offset, h))
    top = {}
    for i in sorted(loc):
        r = loc[i]
        obs = [
            (max(z[0] for z in r), "raw"),
            (max(z[1] for z in r), "confidence"),
            (sum(z[2] for z in r) / len(r), "aligned"),
            (sum(z[0] for z in r) / len(r), "mean"),
        ]
        if r[0][3] == 0:
            obs.append((r[0][0], "prefix"))
        for val, name in obs:
            if name not in top or val > top[name].score:
                top[name] = s.Winner(s.Address(i[0], i[1] + 1), float(val))
    return top


@pytest.mark.parametrize("q,n", [(959, 1), (320, 641), (575, 1047)])
def test_literal(q, n):
    rng = np.random.default_rng(67)
    bands = [np.where(s.mask(b - a), rng.normal(size=(b - a, 96)), -np.inf) for a, b in s.windows(q, n)]
    answers, meta = s.combine(q, n, bands)
    ref = literal(q, n, bands)
    assert meta.candidates == sum(min(96, n - a) for a in range(n))
    for arm, out in ref.items():
        assert answers[arm].address == out.address
        assert abs(answers[arm].score - out.score) < 1e-10
        count = 1 if arm == "prefix" else len(bands)
        assert s.combine(q, n, iter(bands[:count]), (arm,))[0][arm] == answers[arm]


def test_constant_shift_and_global_tie():
    q, n = 39, 4096
    exact = np.zeros((n, 96))
    exact[2541, 95] = exact[-1, 0] = 1
    bands = [
        np.where(s.mask(b - a), exact[a:b] - 100 * i, -np.inf)
        for i, (a, b) in enumerate(s.windows(q, n))
    ]
    out, info = s.combine(q, n, bands)
    assert info.shared > 0 and info.rms == 0
    assert out["aligned"] == s.Winner(s.Address(2541, 96), 1.0)
    assert out["raw"].address.left == out["mean"].address.left == 0
    with pytest.raises(ValueError):
        s.combine(q, n, bands[:-1])
    bands[1][-1, -1] = 0.0
    with pytest.raises(ValueError):
        s.combine(q, n, bands)
