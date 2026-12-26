from itertools import product
import math

import pytest
import torch
from equisymbol.visual_dialogue import complete_path as law, surface


def test_sharp_certificate_and_mean_order():
    for p in product((0.05, 0.49, 0.5, 0.6, 1.0), repeat=4):
        values = -torch.tensor(p, dtype=torch.float64).log()
        risk = law.aggregate(values, "tilt").item()
        mean = law.aggregate(values, "mean").item()
        Z = 4 * math.expm1(risk)
        assert mean <= risk + 1e-13 and risk <= values.max().item() + 1e-13
        assert abs(Z - sum((1 - u) / u for u in p)) < 1e-11
        assert Z + 1e-12 >= sum(u <= 0.5 for u in p)
        if Z < 1 - 1e-12:
            assert min(p) > 0.5
    tied = law.aggregate(
        torch.tensor([math.log(2), 0.0, 0.0, 0.0], dtype=torch.float64), "tilt"
    )
    assert 4 * math.expm1(tied.item()) == pytest.approx(1)


@pytest.mark.parametrize("rule", ("mean", "tilt"))
def test_legal_gradient(rule):
    g = torch.Generator().manual_seed(17)
    x = torch.randn((4, surface.SIZE), generator=g, dtype=torch.float64)
    x[:, surface.CONTENT + 1] = 2000
    x[:, -1] = 9000
    x.requires_grad_()
    seq = (145, surface.STOPS[1])
    risk, _ = law.loss(x, [seq, seq], rule)
    risk.backward()
    with torch.no_grad():
        indices = list(range(surface.CONTENT)) + list(surface.STOPS)
        p = x[:, indices].softmax(-1)
        j = (145, -1, 145, -1)
        y = p[range(4), j]
        p[range(4), j] -= 1
        w = y.reciprocal() if rule == "tilt" else torch.ones_like(y)
        p *= w[:, None] / w.sum()
        torch.testing.assert_close(x.grad[:, indices], p, atol=1e-13, rtol=1e-12)
        assert (
            x.grad[:, surface.CONTENT + 1].abs().sum() == 0
            and x.grad[:, -1].abs().sum() == 0
        )
        assert law.aggregate(-y.log(), rule).item() == pytest.approx(risk.item())


def test_extreme_actions_and_rejection():
    f = torch.tensor([0.0, 0.0, 1e4, 0.0], requires_grad=True)
    z = law.aggregate(f, "tilt")
    z.backward()
    assert torch.isfinite(z) and f.grad.tolist() == [0.0, 0.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        law.positions(None, [[1, 0], [1, 0]])
    with pytest.raises(ValueError):
        law.positions(None, [[1, 0], [2, 0]])
    with pytest.raises(ValueError):
        law.positions(None, [[151643, 151645]] * 2)
    with pytest.raises(ValueError):
        law.aggregate(f, "weight")
