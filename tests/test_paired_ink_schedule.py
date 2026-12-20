import math
import numpy as np
import torch
from research.paired_ink import fit


def test_training_reduction_and_schedule():
    steps = 3840
    assert math.isclose(fit.rate(192, steps), 0.002)
    assert math.isclose(fit.rate(steps, steps), 0.0002)
    batches = list(fit.batch(64, np.random.default_rng(411), epochs=3, size=8))
    assert len(batches) == 24
    for i in range(3):
        assert np.array_equal(
            np.sort(np.concatenate([j for e, k, j in batches if e == i + 1])),
            np.arange(64),
        )
    torch.manual_seed(11)
    q = fit.model.Question()
    y = torch.tensor([[3, 1, 0], [4, 6, 1], [0, 3, 0]])
    p = q(torch.randn(3, 52, 16, 16), torch.tensor([51, 48, 42]))
    v = fit.model.loss(p, *y.T)
    assert abs(fit.manual(p, y) - float(v.detach())) < 1e-5
    v.backward()
    assert math.isfinite(float(torch.nn.utils.clip_grad_norm_(q.parameters(), 1.0)))
