import numpy as np
import pytest
import torch
from safetensors.torch import load, save
from research.visual_subject_role import fit, study as s


def test_fixed_plan():
    assert fit.STEPS == 18432 and fit.rate(768) == 0.0015
    assert fit.rate(fit.STEPS) == 0.00005
    for i in (0, fit.STEPS + 1):
        with pytest.raises(ValueError):
            fit.rate(i)
    rng = np.random.default_rng(s.SEED)
    for _ in range(2):
        indices = np.stack([fit.expand(ids) for ids in fit.indices(rng)])
        assert indices.shape == (1536, 32)
        assert np.array_equal(np.sort(indices.ravel()), np.arange(s.N))
        assert (np.diff(indices.reshape(-1, 4)) == 1).all()


def test_original_and_restored():
    before = []
    for name in s.FITS:
        torch.manual_seed(s.SEED)
        state = fit.snapshot(fit.model.network(name))
        h = fit.bytes_digest(state)
        assert fit.bytes_digest(load(save(state))) == h
        before.append(h)
    assert before[1] == before[2] != before[0]
