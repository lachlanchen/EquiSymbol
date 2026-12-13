from types import SimpleNamespace
import numpy as np
import pytest
import torch

from research.stream_hand_samples import RANGE, Hand, indices, recount
from research.prepare_stream_hands import signature


def test_camera_identity_and_repeated_input():
    x = np.zeros((32, 32), np.uint8) + 255
    x[5:25, 7:10] = 0
    base = signature(x, True)
    assert signature(x.copy(), True) == base
    x[6, 7] = 127
    assert base[0] != signature(x, True)[0] and base[1] != signature(x, True)[1]


@pytest.mark.parametrize("alone", [False, True])
def test_sampler_matches_independent_scalar_and_repeats(alone):
    tables = torch.tensor([[0, 5], [5, 0], [5, 700001], [700006, 3]])
    seeds = torch.randint(RANGE, (5000, 8), generator=torch.Generator().manual_seed(13))
    labels = torch.tensor([[0, 0, 1, 2, 3, -100, 2]]).repeat(len(seeds), 1)
    visible = torch.ones_like(labels, dtype=torch.bool)
    visible[::2, 1] = False
    ids, replace, retry, fail = indices(labels, visible, tables, seeds, alone)
    actual = torch.stack([ids, replace, retry, fail], dim=-1)
    assert np.array_equal(
        actual.numpy(),
        recount(labels.tolist(), visible.tolist(), tables.tolist(), seeds.tolist(), alone),
    )
    assert not fail.any()
    assert not replace[:, [2, 5]].any() and not replace[::2, 1].any()
    assert torch.equal(actual[:, 3], actual[:, 6])
    assert torch.equal(actual[1::2, 0], actual[1::2, 1])
    assert abs(float(replace[:, 3].float().mean()) - (0.5 if alone else 0.25)) < 0.03


def test_rejection_at_range_boundary_and_fail_closed():
    # 2^32 leaves one value outside the largest multiple of three.
    seeds = torch.tensor(
        [[0, 0, 0, RANGE - 1, 0, 5, 0, 0], [0, 0, 0, RANGE - 1, 0, RANGE - 1, 0, RANGE - 1]]
    )
    raw = indices(
        torch.zeros(2, 1, dtype=torch.int64),
        torch.ones(2, 1, dtype=torch.bool),
        torch.tensor([[5, 3]]),
        seeds,
    )
    assert [x.flatten().tolist() for x in raw] == [[7, 5], [True, True], [True, True], [False, True]]
    with pytest.raises(AssertionError):
        Hand.report(SimpleNamespace(sum=torch.tensor([0, 0, 0, 0, 0, 2, 1, 0, 0])))
