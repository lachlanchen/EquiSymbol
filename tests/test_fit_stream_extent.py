from types import SimpleNamespace
import numpy as np
from research.fit_stream_extent import matrix, fit, objective, gradient_check


def test_alternative_labels_and_convexity():
    examples = []
    rng = np.random.default_rng(2343)
    for i in range(12):
        x = rng.normal(size=(11, 6))
        x[np.arange(11)[:, None] + np.arange(6)[None] >= 11] = -np.inf
        examples.append(
            matrix(SimpleNamespace(scores=x, positions=[(1, 2), (2, 4), (10, 11)], blank=i / 11))
        )
    assert gradient_check(examples) < 1e-8
    for d in [2, 5]:
        a = fit(examples, d)
        b = np.array(a["coefficients"])
        assert len(b) == 2 * d and a["initial"] > a["regularized_loss"]
        v = rng.normal(size=2 * d)
        step = objective(b + v, examples)[0] - objective(b, examples)[0] - objective(b, examples)[1] @ v
        assert step >= 0.005 * v @ v
