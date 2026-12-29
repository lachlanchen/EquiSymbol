"""Accounting for unlabelled and padded sites on the full-observation course."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from equisymbol.document_eye import full_vision as v
from research.page_vision import batches as a, training as t, fit, preflight


def test_all_differences():
    data = preflight.proof()
    assert sum(data["zero_counts"]) == 28560
    assert data["zero_counts"][-1] and len(data["zero_counts"]) == 4


def course():
    return SimpleNamespace(
        steps=a.PASSES, limit=1, data={"course": {"train": {"sites": 13, "labels": 12}}}
    )


@pytest.mark.parametrize("kind", v.KINDS)
def test_fit_mask_and_costs(kind):
    torch.manual_seed(42)
    bank = torch.nn.functional.normalize(torch.randn(v.SIZE, v.D))
    learner = v.Reader(kind, bank)
    x = torch.randn(
        1, 16, learner.observe.in_features + learner.coordinates.in_features
    )
    y = torch.arange(16)[None]
    y[0, 1] = -1
    live = torch.arange(16)[None] < 13
    hidden = torch.arange(16)[None] % 4 == 1
    loss, state = a.spectral(learner, (x, y, live), hidden, amp=False)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in learner.parameters()
    )
    assert torch.isclose(
        loss, state[1] + (0.5 if kind in ("predict", "code") else 0) * state[2]
    )
    assert state[4:].tolist() == [10, 3, 13, 12]
    assert t.count(learner)["regenerated"] == (kind == "code")
    assert "bank" not in learner.state_dict()
    matrix = np.asarray(
        [
            [i, a.rate(i, a.PASSES), *state.tolist(), 1.25]
            for i in range(1, a.PASSES + 1)
        ],
        dtype=np.float32,
    )[:, None]
    assert fit.verify(matrix, course())[-1]["training"] == 10
    matrix[0, 0, t.LOG.index("sites")] += 1
    with pytest.raises(AssertionError):
        fit.verify(matrix, course())


def test_identical_starts_across_arms():
    bank = torch.nn.functional.normalize(torch.randn(v.SIZE, v.D))
    starts = []
    for arm in v.KINDS:
        torch.manual_seed(333)
        starts.append(t.fingerprint(v.Reader(arm, bank)))
    assert len(set(starts)) == 1
