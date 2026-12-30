import pytest
import torch
from types import SimpleNamespace
from equisymbol import alphabet_attention as baseline, paper_projection as slim


@pytest.mark.parametrize("block", [1, 2, 17, 127])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_empty_output_channel_keeps_all_posteriors(block, seed):
    r = torch.Generator().manual_seed(seed)
    x = torch.randn(5, 16, generator=r)
    keys = torch.randn(83, 16, generator=r)
    # One nonzero term gives a tie even when a BLAS tail kernel rounds sums differently.
    x[0].zero_()
    x[0, 0] = 1
    # Make the winner occur at two nonconsecutive locations.
    keys[[2, -1]] = x[0] * 200
    values = torch.randn(83, 128, generator=r)
    args = (
        x,
        keys,
        values,
        3.0,
        torch.arange(len(keys)),
        torch.tensor([False, True, False, True, False]),
        torch.tensor([1, 2, 3, 1, 0, 42]),
        torch.tensor([True, True, True, False, True, True]),
        0.1,
    )
    y = baseline.sequential(*args, block=block)
    z = slim.scores_only(*args, block=block)
    assert y[0].equal(z[0]) and y[1].equal(z[1])
    assert y[1][0].item() == 2 and y[1][1].item() == 0
    assert y[2].size() == (5, 128) and z[2].size() == (5, 0)


def test_no_shared_mutation():
    original = SimpleNamespace(
        device=torch.device("cpu"), contraction=baseline.sequential
    )
    engine = SimpleNamespace(
        camera=SimpleNamespace(mode="words", system=original), model=None
    )
    reduced = slim.project(engine)
    assert engine.camera.system is original
    assert original.contraction is baseline.sequential
    assert reduced.camera.system.contraction is slim.scores_only
    with pytest.raises(ValueError):
        slim.project(reduced)
    original.device = torch.device("cuda")
    with pytest.raises(ValueError):
        slim.project(engine)
