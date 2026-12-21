import numpy as np
import pytest
import orjson
from equisymbol.optimal_view import rectangle
from research.optimal_view.audit import independently


def test_independent_integers_order_and_rgb():
    rng = np.random.default_rng(410411)
    for h, w in [
        (1, 1),
        (1, 384),
        (2, 2),
        (3, 8),
        (15, 25),
        (18, 20),
        (24, 16),
        (95, 4),
        (384, 1),
    ]:
        for m in (
            np.ones((h, w)),
            (rng.random((h, w)) > 0.4) + 1e-33,
            rng.random((h, w)),
        ):
            p = m / m.sum()
            target = orjson.loads(orjson.dumps(rectangle(p, (595, 1007))))
            pred, n, t = independently(p.tolist(), (595, 1007))
            assert pred == target
            assert n == (h * (h - 1) // 2 or 1) * (w * (w - 1) // 2 or 1)
            assert 1 <= t <= n
    with pytest.raises(ValueError):
        independently(np.ones((11, 23)), (13, 17))
