import pytest
import torch
from equisymbol.visual_dialogue import reading_rotation as r
from research.reading_rotation import trial, replay


@pytest.mark.parametrize("arm", r.ARMS)
def test_initial_derivative_and_local_margins(arm):
    torch.manual_seed(11)
    z = r.Rotation(arm).vectors[0].detach().double().requires_grad_()
    x = torch.randn(3, r.WIDTH, dtype=torch.float64)
    dy = torch.randn_like(x)
    maps = (r.plane if arm == "plane" else r.tile)(z)
    y = r.change(x, maps)
    assert torch.equal(x, y)
    (actual,) = torch.autograd.grad(y, z, dy)
    ref = trial.tangent(arm, z.detach(), x, dy)
    torch.testing.assert_close(actual, ref, atol=1e-10, rtol=1e-10)
    z = z.detach().float() + torch.randn_like(z.float()) * 0.005
    maps = (r.plane if arm == "plane" else r.tile)(z)
    raw = x.bfloat16()
    out = r.change(raw, maps)
    report = replay.diagnostic(arm, z, raw, out, torch.randn(64, r.WIDTH).bfloat16())
    assert report["scores"] == 3 * 64
    if arm == "plane":
        bounds = report["bounds"]
        assert (
            bounds["projected"]["including_roundoff"]
            >= bounds["ambient"]["including_roundoff"]
            > 0
        )
    else:
        assert report["relative_gram_live"] > 0
