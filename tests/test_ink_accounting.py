"""Training consistency without images, training material or a model restore."""

import copy
import numpy as np
import pytest
import torch

from research.glyph_law.audit_fit import recount, groups, journal, digest


def test_packed_counts():
    a = np.zeros((4, 15, 4), np.uint16)
    a[0, :4, 0] = [1, 2, 3, 4]
    a[1, 9:, 0] = 5
    a[2, 7:, 0] = 5
    a[3, :, 0] = 5
    actual = recount(a, True, True)
    assert actual.tolist() == [27, 1, 1, 1, 1, 29, 8, 7, 3, 3]
    with pytest.raises(AssertionError):
        recount(a, False, False)
    a[1, 10, 0] = 1
    with pytest.raises(AssertionError):
        recount(a, True, True)


def test_opt_steps_and_finiteness():
    state = {}
    roles = []
    for i, (role, rate) in enumerate(
        zip(("paint", "decoder", "page"), (0.001, 0.00015, 0.000025), strict=True)
    ):
        state[i] = dict(step=torch.tensor(8.0), exp_avg=torch.ones(4), exp_avg_sq=torch.ones(4))
        roles.append(
            dict(params=[i], kind=role, weight_decay=0.0, lr=0.08 * rate, eps=1e-8, betas=(0.9, 0.95))
        )
    fixture = dict(state=state, param_groups=roles)
    out = groups(fixture, 8, False, "shared")
    assert out["tensors"] == 3
    with pytest.raises(AssertionError):
        groups(fixture, 7, False, "shared")
    damaged = copy.deepcopy(fixture)
    damaged["state"][2]["exp_avg_sq"][1] = -0.1
    with pytest.raises(AssertionError):
        groups(damaged, 8, False, "shared")
    with pytest.raises(AssertionError):
        digest(dict(bad=torch.tensor([float("nan")])))


def test_block_counts():
    counts = np.array([[5, 4, 1, 0, 0, 1, 2, 2, 1, 0]])
    card = dict(
        arm="displaced",
        active=10,
        eligible=2,
        draws=5,
        updates=1,
        clip_events=1,
        predictor_clip_events=0,
        seconds=0.8,
        moved=2,
    )
    curve = [
        dict(
            card,
            step=1,
            mean=1.0,
            sum_loss=10.0,
            distance=1.0,
            cosine=0.5,
            weighted=1.05,
            predictor_norm_max=0.8,
            norm_max=3.0,
        )
    ]
    card["checked_pixels"] = 5
    assert journal(card, curve, counts, forecast=True)["cosine"] == 0.5
    curve[0]["moved"] = 0
    with pytest.raises(AssertionError):
        journal(card, curve, counts, forecast=True)
