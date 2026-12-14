import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from radial.stream_column_phase import Phase, DILATIONS, locate, lift, intervals, observed
from research.fit_column_phase import labels, loss_parts, pad


def test_signed_no_wrap_bound():
    # All 3^9 perturbations, including adversarial sawtooth noise.
    err = np.array(list(itertools.product([-0.11, 0, 0.11], repeat=9)))
    true = np.arange(9) * 0.25
    measured = (true + err + 17.5) % 1 - 0.5
    delta = np.diff(measured)
    reconstructed = np.cumsum(delta - np.floor(delta + 0.5), axis=1)
    assert np.max(np.abs(reconstructed - true[1:])) <= 0.22 + 1e-12
    assert set(np.rint(reconstructed[:, -1])) == {2}
    for i in (0, 1, 7, 38, len(err) - 1):
        values = lift(measured[i])
        np.testing.assert_allclose(values - values[0], true + err[i] - err[i, 0], atol=1e-11)


def test_half_turn_is_a_real_boundary():
    np.testing.assert_equal(lift([0.0, 0.5, 1.0]), [0.0, -0.5, -1.0])
    assert len(lift([])) == 0
    with pytest.raises(ValueError):
        lift([math.nan])


def test_exact_angle_and_density_round_to_the_same_boundaries():
    bounds = torch.tensor([[[0.0, 8.0], [8.0, 36.0], [36.0, 64.0], [64.0, 104.0], [104.0, 180.0]]])
    truth = labels(pad(bounds), torch.arange(180)[None] + 0.5, torch.ones((1, 1)))
    profile = torch.stack(truth)[:, 0].numpy()
    target = [0, 8, 36, 64, 104, 180]
    for rule in ("phase", "rate"):
        # At a pitch change, center samples lie half a pixel to either side
        # with unequal slopes. Interpolating them introduces this exact shift.
        wanted = np.array(target, dtype=float)
        if rule == "phase":
            widths = np.diff(wanted)
            wanted[1:-1] += widths[1:] / (widths[:-1] + widths[1:]) - 0.5
        got = locate(profile, rule)
        np.testing.assert_allclose(got, wanted, atol=2e-4)
        np.testing.assert_array_equal(np.rint(got), target)
    profile[2] += 0.004
    assert len(locate(profile, "rate")) == len(target) + 1
    assert len(locate(profile, "phase")) == len(target)


def test_gap_integral_and_target():
    bounds = pad(torch.tensor([[[12.0, 20.0], [27.0, 90.5], [90.5, 109.0]]]))
    truth = labels(bounds, torch.arange(128)[None] + 0.5, torch.ones((1, 1)))
    turn, sine, rate, covered = truth
    torch.testing.assert_close(rate.sum(), torch.tensor(3.0))
    assert torch.equal(rate[0, 20:27], torch.zeros(7))
    assert float(covered[0, 25]) == 0 and float(turn[0, 25]) == 1 and float(sine[0, 25]) == 0
    # Padded ends allow a constant neutral margin before and after all cells.
    for k in ("phase", "rate"):
        a = locate(torch.stack(truth)[:, 0].numpy(), k)
        assert abs(a[0] - 12) < 1e-3 and abs(a[-1] - 109) < 1e-3


def test_multiple_sequential_rows_are_differentiable():
    torch.manual_seed(994)
    raw = Phase()
    rows = torch.rand(5, 32, 128)
    pred = raw(rows)
    assert pred.shape == (5, 4, 128)
    truth = labels(
        pad(torch.tensor([[[0.0, 64.0], [64.0, 128.0]]]).repeat(5, 1, 1)),
        torch.arange(128)[None].expand(5, -1) + 0.5,
        torch.ones((5, 1)),
    )
    value = loss_parts(pred, truth).sum()
    value.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in raw.parameters())
    assert (observed(pred)[2] > 0).all()
    with pytest.raises(ValueError):
        raw.filters()


def test_fold_batch_and_residual_into_export():
    torch.manual_seed(7124)
    m = Phase()
    for _ in range(3):
        m(torch.rand(2, 32, 271))
    m.eval()
    x = torch.rand(1, 32, 379)
    y = m(x)
    pars = torch.tensor(m.filters())
    assert pars.numel() == 34276
    assert sum(p.numel() for p in m.parameters()) == 34628
    for d in DILATIONS:
        bias, weight, pars = pars.split([32, 3072, pars.numel() - 3104])
        x = F.relu(F.conv1d(x, weight.reshape(3, 32, 32).permute(2, 1, 0), bias, padding=d, dilation=d))
    result = F.conv1d(x, pars[4:].reshape(32, 4).T[:, :, None], pars[:4])
    torch.testing.assert_close(result, y, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize("rule", ["phase", "rate"])
def test_reject_bad_profiles(rule):
    a = np.zeros((4, 64))
    assert locate(a, rule) == []
    a[2, 1] = -1
    with pytest.raises(ValueError):
        locate(a, rule)
    with pytest.raises(ValueError):
        intervals([1.0, 0.0], [0.0, 1.0], 6)


def test_address_only_augmentation_uses_same_preimage_at_boundaries():
    a = torch.tensor([[[0.0, 8.25], [8.25, 21.1], [21.1, 34.5]]])
    _, _, rate, _ = labels(pad(a), 0.5 * torch.arange(72)[None] + 0.25, torch.full((1, 1), 0.5))
    torch.testing.assert_close(rate.sum(), torch.tensor(3.0))
    assert (rate >= 0).all()
