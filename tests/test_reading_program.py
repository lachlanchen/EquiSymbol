"""Check the two device calls without using any corpus evaluation question."""

import pytest
import torch
from equisymbol import reading_program as plan
from equisymbol.context_reader import ContextReader
from equisymbol.visual_moments import decision


def test_minimal_program_width():
    for widths in (plan.BUCKETS, plan.WIDTHS):
        for j in range(1, 961):
            k = plan.ceiling(j, widths)
            assert k >= j and all(i < j or i >= k for i in widths)
        for j in [-1, 0, True, 2.7, 961]:
            with pytest.raises(ValueError):
                plan.ceiling(j, widths)


def test_reject_changing_parameters():
    with pytest.raises(ValueError):
        plan.matrices(ContextReader().eval())


@torch.inference_mode()
def test_full_program_and_boundary_positions():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(402)
        model = ContextReader().eval().requires_grad_(False)
        packed = plan.Plan(model, reference=True)
        assert len(packed.weights) == 4 + 4 * (len(model.encoder.layers) + len(model.blocks)) == 28
        for n, m, p in [
            (192, 1, 1),
            (192, 96, 96),
            (384, 19, 239),
            (576, 109, 413),
            (768, 32, 606),
            (960, 96, 864),
        ]:
            phase = packed.phases(n)
            assert phase[0].shape == (2, 1, (n + 6) // 4, 1, 32)
            x = torch.randn(1, n, 128).bfloat16()
            marks = torch.rand(1, n, plan.CHANNELS)
            sizes = torch.tensor([[m, p]], dtype=torch.long)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                expected = decision(model, x, marks, sizes)
                actual = packed(x, marks, sizes, phase)
            assert torch.equal(actual, expected)
            i, j = divmod(int(actual[0, 0]), plan.INTERVAL)
            assert m <= i <= i + j < m + p and torch.isfinite(actual).all()


def test_shared_rounding_matters():
    a = torch.tensor(1 + 1 / 128, dtype=torch.bfloat16)
    b = torch.tensor(1 - 1 / 128, dtype=torch.bfloat16)
    c = torch.tensor(1, dtype=torch.bfloat16)
    assert (a * b - c * c).item() == 0 and (a.float() * b.float() - 1).item() < 0
