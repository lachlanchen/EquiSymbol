import numpy as np
import pytest

from research import schedule_stream_visible as q


def samples(n=131):
    rng = np.random.default_rng(12223)
    source = rng.integers(3, 1300, n)
    length = rng.integers(1, 512, n)
    source[-4:] = [4096, 4097, 4095, 4096]
    length[-4:] = [2048, 2048, 2049, 100]
    return q.Sheet(source, length * 2, length, np.arange(n) % len(q.SOURCES))


def test_exhaustion_and_disabled_ghosts():
    c = samples()
    a = q.build(c, "all", 1)
    receipt = a.describe()
    kept = np.flatnonzero(c.groups() >= 0)
    assert receipt["requests"] == len(c) - 2
    assert receipt["actions"] == int(c.length[kept].sum())
    found = []
    for k, t in enumerate(a.batch):
        s, w = int(t["s"]), int(t["t"])
        assert int(t["n"]) <= q.capacity(s, w) * 2
        lanes = [a.half(k, side) for side in (0, 1)]
        assert len(lanes[0][0]) == len(lanes[1][0])
        ids = np.concatenate([j[:-1] if ghost else j for j, ghost in lanes])
        assert len(ids) == int(t["n"])
        assert c.length[ids].sum() == t["active"]
        assert c.length[ids].max() <= w and c.source[ids].max() <= s
        assert np.all((c.kind[ids] == len(q.SOURCES) - 1) == t["method"])
        found.extend(ids.tolist())
    assert sorted(found) == kept.tolist()


def test_repeats_and_plan():
    c = samples(3170)
    a = q.build(c, "all", 2)
    b = q.build(c, "review", 3)
    assert np.array_equal(a.batch, q.build(c, "all", 2).batch)
    assert not np.array_equal(a.batch, q.build(c, "all", 3).batch)
    counts = np.bincount(b.rows, minlength=len(c))
    expected = np.array([q.BOOST.get(q.SOURCES[k], 0) for k in c.kind]) * (c.groups() >= 0)
    assert np.array_equal(counts, expected)
    unit = q.SECONDS / len(a.batch)
    merged, info = q.select([a, b], [unit * 0.3, unit * 0.1])
    assert info["stages"] == 2
    assert merged.describe()["requests"] == len(a.rows) + len(b.rows)
    assert sorted(merged.rows.tolist()) == sorted(np.r_[a.rows, b.rows].tolist())
    assert sorted(
        np.concatenate(
            [merged.rows[int(m["p"]) : int(m["p"]) + int(m["n"])] for m in merged.batch]
        ).tolist()
    ) == sorted(merged.rows.tolist())
    small, info = q.select([a, b], [unit * 1.5, unit])
    assert info["stages"] == 0 and info["seconds"] <= q.SECONDS
    assert np.array_equal(a.batch[: len(small.batch)], small.batch)
    with pytest.raises(ValueError):
        q.select([a, b], [np.nan, unit])


def test_development_and_shape_bounds():
    c = samples(4436)
    dev = q.build(c, "dev", 700)
    ids = dev.rows
    assert np.unique(ids).size == len(ids) == 11 * q.MONITOR
    assert np.all(np.bincount(c.kind[ids]) == q.MONITOR)
    assert not np.any(dev.batch["method"])
    for s in q.S:
        for t in q.T:
            m = q.capacity(s, t)
            assert 1 <= m <= 512 and m * (s + t) <= 65536 and m * t <= 14336 and m * t * s <= 8388608
