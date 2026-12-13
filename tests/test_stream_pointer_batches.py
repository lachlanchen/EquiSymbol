import numpy as np
import pytest
import torch

from research.stream_pointer_batches import (
    Measurements,
    learning_rate,
    plans,
    labels,
    fingerprint,
    struct,
)


def roster():
    return np.array(
        [
            (i, i, i, v, q, p, k, s, count)
            for i, (v, q, p, k, s, count) in enumerate(
                ((1, 3, 5, 0, 0, 1), (0, 5, 5, 8, 1, 2), (0, 2, 6, 18, 3, 1), (1, 2, 1, 26, 4, 1))
            )
        ],
        dtype=struct.lens.data.INDEX,
    )


def test_balanced():
    rows = roster()
    expected = plans(rows)
    assert len(expected) == 5 and len({fingerprint(v) for v in expected}) == 5
    for a, b in zip(expected, plans(rows), strict=True):
        assert fingerprint(a) == fingerprint(b)
        [(n, ids)] = a
        assert n == 64 and sorted(ids) == [0, 0, 0, 1, 2, 3, 3, 3]
    rates = [learning_rate(i, 200) for i in range(1, 201)]
    assert rates[9] == pytest.approx(0.0006) and rates[-1] == pytest.approx(0.00006)
    assert np.diff(rates[:10]).min() > 0 and np.diff(rates[9:]).max() < 0


@pytest.mark.parametrize(
    "capacity", [0, 1, 447, 448 * 7, 448 * 8, 448 * 9, 448 * 18, 448 * 26, 448 * 29, 2**30]
)
def test_cached_and_mapped_attention_are_identical(tmp_path, capacity):
    r = roster()
    keys = np.arange(1, 30)
    layout = np.arange(29 * 48, dtype=np.uint8).reshape(29, 48)
    x = np.random.default_rng(9895).integers(256, size=(29, 448), dtype=np.uint8)
    x.tofile(tmp_path / "mapped")
    mem = np.memmap(tmp_path / "mapped", "u1", "r").reshape(29, 448)
    truth = np.array([4 * 96, 0, 96, 5, 0])
    cached = Measurements(r, keys, truth, layout, mem, "cpu", capacity)
    loc = [3, 1, 0, 1, 2, 0]
    page, gold = cached.batch(64, loc)
    assert cached.cut in (0, 8, 18, 26, 29) and cached.cut * 448 <= capacity
    assert gold.tolist() == [[192, -1], [480, 576], [672, -1], [480, 576], [197, -1], [672, -1]]
    for i, j in enumerate(loc):
        row = r[j]
        q, p = page.sizes[i].tolist()
        a = int(row["keys"])
        for col, source in zip(page[:3], [keys, layout, x], strict=True):
            np.testing.assert_array_equal(col[i, : p + q], source[a : a + p + q])
            assert torch.count_nonzero(col[i, p + q :]) == 0
    without = Measurements(r, keys, truth, layout, None, "cpu")
    alt, _ = without.batch(64, loc)
    assert alt.attention is None and torch.equal(alt.source, page.source)


@pytest.mark.parametrize(
    "bad", [[384, 0, 0, 5, 0], [384, 0, 97, 6, 0], [384, 0, 97, 5, 1], [384, 0, 97, 5]]
)
def test_invalid_address(bad):
    with pytest.raises(ValueError):
        labels(roster(), 64, np.asarray(bad))
