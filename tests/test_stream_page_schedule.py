from research import stream_page_schedule as routing
from collections import Counter
import numpy as np
import pytest


def fake():
    return {
        p: {"groups": {k: {"pages": 67 + i * 4} for i, k in enumerate(routing.GROUPS)}}
        for p in ("fit", "dev")
    }


def test_full_and_partial_draws():
    data = fake()
    n = sum(routing.sizes(data, "fit").values())
    for size in [3, 7, (n * 7) // (6 * routing.BATCH)]:
        order, spec = routing.shuffled(data, size)
        assert np.array_equal(order, routing.shuffled(data, size)[0])
        pairs = routing.unpack(order).reshape(-1, 2)
        assert len(pairs) == size * routing.BATCH
        assert len(set(map(tuple, pairs))) == min(len(pairs), n)
        for i, (key, v) in enumerate(spec["groups"].items()):
            counts = Counter(pairs[pairs[:, 0] == i, 1])
            assert min(counts) >= 0 and max(counts) < v["available"]
            assert sum(counts.values()) == v["windows"]
            assert max(counts.values()) <= 2
            assert len(counts) == v["unique"]
            if key in routing.PINNED:
                assert len(counts) == v["available"]
    with pytest.raises(ValueError):
        routing.shuffled(data, size + 1)
    with pytest.raises(ValueError):
        routing.shuffled(data, 1)


def test_caps_and_validation():
    rng = np.random.default_rng(142)
    for _ in range(100):
        n = int(rng.integers(2**15, 2**25))
        sec = rng.uniform(0.05, 0.45)
        t = routing.steps(n, sec)
        assert t % 256 == 0 and t * 128 <= n * 7 // 6 and t * sec <= 32400
        assert (t + 256) * 128 > n * 7 // 6 or (t + 256) * sec > 32400
    data = fake()
    data["dev"]["groups"]["library"]["pages"] = 3
    v, h = routing.validation(data)
    assert h["windows"]["library"] == 3 and h == routing.validation(data)[1]
    assert len(set(map(tuple, np.concatenate(v)))) == 3 + 12 * 64
