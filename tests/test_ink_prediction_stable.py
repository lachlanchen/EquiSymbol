import math
import torch
import pytest
from research.ink_prediction import stable as z, rivals
from equisymbol.visual_dialogue import ink_prediction as k
import numpy as np


def tree():
    return k.Hierarchy.from_paths(
        np.array([10, 11, 0, 10, 12, 0, 8, 0, 2, 3]), np.array([0, 3, 6, 8, 9]), 2
    )


def test_near_certain_target():
    # An off-target tail below half a unit in the last place near one
    # is still large enough to move the square-root threshold by 4e-9.
    r = torch.tensor([[1.0, 4e-17, 0.0, 0.0, 0.0]], dtype=torch.float64)
    q = torch.tensor([[0.5, 0.5, 0.0, 0.0, 0.0]], dtype=torch.float64)
    test = z.tests(q, r, torch.tensor([0]), tree())[0]
    assert not test.any()
    assert float(r[0, 0]) == 1.0 and float(r[0, 1:].sum()) > 0.0
    with pytest.raises(ArithmeticError):
        rivals.tests(q, r, torch.tensor([0]), tree())


def test_trace_and_agreement_away_from_one():
    v = z.c.read(z.s.path("roundoff"), z.TRACE)["operands"]
    p = v["off_target"]
    x = v["largest_non_target"]
    a = torch.tensor([[v["t"], 0.0, x, p - x, 0.0]], dtype=torch.float64)
    assert math.isclose(z.complement(a, torch.tensor([0])).item(), p, rel_tol=1e-12)
    assert v["weak"] > sum(v["charge"]) + z.TOL
    assert v["stable"] < sum(v["charge"])
    assert z.tests(a, a, torch.tensor([0]), tree())[0, 0].item()
    g = torch.Generator().manual_seed(127)
    y = torch.randint(5, (4000,), generator=g)
    q, r = [
        torch.randn(4000, 5, generator=g, dtype=torch.float64).softmax(-1)
        for _ in range(2)
    ]
    r *= 0.4
    r[torch.arange(len(y)), y] += 0.6
    assert torch.equal(z.tests(q, r, y, tree()), rivals.tests(q, r, y, tree()))
