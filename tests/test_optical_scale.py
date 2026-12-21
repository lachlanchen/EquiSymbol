from types import SimpleNamespace

import pytest
import torch

from equisymbol import optical_scale as optics


def test_rounding_can_differ():
    x = torch.tensor([[2.0**-149] * 2], dtype=torch.float32)
    v = torch.tensor([[0.5], [0.5]], dtype=torch.float32)
    # Explicitly round both products before adding, without any fusion.
    assert ((x.reshape(-1) * v.reshape(-1)).sum() == 0).item()
    assert optics.numerator(x, v).item() == 2.0**-149
    assert ((x * optics.LIFT) * 2.0**-24).min().item() == 2.0**-109


@pytest.mark.parametrize("n,b", [(7, 1), (7, 2), (2155, 1024), (131, 127)])
def test_full_cpu_contraction(n, b):
    torch.manual_seed(88)
    x = torch.nn.functional.normalize(torch.randn(15, 64))
    k = torch.nn.functional.normalize(torch.randn(n, 64))
    k[2] = k[-1] = x[6]
    k[1] = x[7]
    v = torch.rand(n, 16).sub_(0.5).half().float()
    scale = torch.tensor(96.0)
    slots = torch.arange(n)
    gaps = torch.zeros(15, dtype=torch.bool)
    gaps[1] = True
    query = torch.tensor([0, 0, 2, n - 1, 0, 2])
    keep = torch.tensor([1, 1, 1, 1, 0, 1], dtype=torch.bool)
    args = (x, k, v, scale, slots, gaps, query, keep, 0.5)
    standard = optics.sequential(*args, block=b)
    scaled = optics.Scaled(v)(*args, block=b)
    assert torch.equal(standard[0], scaled[0])
    assert torch.equal(standard[1], scaled[1])
    torch.testing.assert_close(standard[2], scaled[2], rtol=0, atol=1e-30)
    head, winner, mean = scaled
    assert winner[1] == 0 and winner[6] == 2 and torch.equal(mean[1], v[0])
    assert torch.equal(head[3], head[4]) and not head[7].any()
    assert head[2, 7] > 0.999


def test_binding_to_one_reader_and_table():
    values = torch.tensor([[0.5, 1.0, -1.0]])
    dummy = SimpleNamespace(
        values=values, contraction=optics.sequential, device=values.device
    )
    original = optics.install(dummy)
    assert original is optics.sequential and isinstance(
        dummy.contraction, optics.Scaled
    )
    with pytest.raises(ValueError):
        optics.install(dummy)
    with pytest.raises(ValueError):
        dummy.contraction(
            values, values, values.clone(), 1.0, None, None, None, None, 0.0
        )
    with pytest.raises(ValueError):
        dummy.contraction(
            values, values, values, 1.0, None, None, None, None, 0.0, block=2048
        )
    dummy.contraction = original


@pytest.mark.parametrize("v", [1.25, 1 / 7, float("nan"), float("inf"), 2.0**-25])
def test_unsafe_table(v):
    with pytest.raises(ValueError):
        optics.Scaled(torch.tensor([[v]], dtype=torch.float32))
