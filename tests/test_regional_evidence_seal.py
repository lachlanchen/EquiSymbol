import numpy as np
import pytest
from equisymbol.visual_dialogue import regional_evidence as e, answer_region as r
from research.regional_evidence import emit, seal


def test_masks_and_corruption():
    hw, size = (2, 3), (11, 9)
    x = np.random.default_rng(20).normal(size=(2, 6, 1152)).astype(np.float16)
    net = {m: e.Field(m.startswith("relative")) for m in e.MODES}
    weights = {m: np.zeros(r.length(m)) for m in ("after", "paired")}
    masks, logits, old, times = emit.predict(net, weights, x, hw, size)
    item = dict(
        masks={m: emit.store(bits) for m, bits in masks.items()},
        logits={m: emit.hexdata(v, "<f4") for m, v in logits.items()},
        after=emit.hexdata(old, "<f8"),
        size=size,
    )
    assert seal.inspect(item, hw, masks, logits, old) < 1e-12
    assert all(a > 0 for a in times.values())
    item["logits"][e.PRIMARY] = ""
    with pytest.raises(ValueError):
        seal.inspect(item, hw, masks, logits, old)


def test_prefix_oracle():
    rng = np.random.default_rng(440)
    for _ in range(90):
        p = rng.random((16, 32))
        a = rng.integers(1, 21, p.shape)
        assert seal.by_order(p, a, e.estimated(a, p)) < 1e-12
    with pytest.raises(ArithmeticError):
        seal.by_order(p, a, p < 0.12)
