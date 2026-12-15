"""Exercise the same grouped and reference fit functions on data-free page streams."""

import numpy as np
import pytest
import torch
from research import train_ilm_pairs as r


def setup():
    rng = np.random.default_rng(712)
    shape = (83, 268)
    visual = rng.integers(0, 256, shape, np.uint8)
    rows = np.repeat(np.arange(8), 11)[:83].astype(np.int32)
    prompts = rng.integers(0, 256, (64, 32, 268), np.uint8)
    lengths = rng.integers(12, 33, 64, np.int32)
    labels = np.tile([[32, 66], [66, 32], [-2, -2], [-2, -2]], (16, 1))
    labels[r.indices(1, 5)[:2]] = -1
    return r.learn.Prepared(visual, rows, prompts, lengths, labels).load()


def test_order():
    assert [y for j in range(2) for k in range(8) for y in r.indices(j, k)] == list(range(64))
    with pytest.raises(ValueError):
        r.summary(torch.zeros(10), 2)


def test_recovery_and_parity(tmp_path):
    page = setup()
    m = r.init()
    initial = r.tools.signature(m)
    assert sum(p.numel() for p in m.parameters()) == 79170
    signatures = []
    for name in r.data.MODES:
        model = r.init()
        assert r.tools.signature(model) == initial
        opt = r.learn.optimizer(model)
        state = dict(step=1, job=dict(name=name), history=[], runs=[])

        def update(m, o, i):
            return r.learn.step(m, o, page.take(r.indices(i - 1, 5)), i, 24, together=name == "grouped")

        v = update(model, opt, 1)
        root = tmp_path / name
        root.mkdir()
        r.tools.save(root, model, opt, state)
        u = update(model, opt, 2)
        result = r.summary(v + u, 2)
        assert result["present"]["fields"] == 4 and result["absent"]["pairs"] == 4
        shadow = r.init()
        other = r.learn.optimizer(shadow)
        old = r.tools.resume(root, shadow, other, state["job"])
        assert old == state
        assert torch.equal(u, update(shadow, other, 2))
        assert r.tools.signature(model) == r.tools.signature(shadow) != initial
        signatures.append(r.tools.signature(shadow))
    assert len(set(signatures)) == 2
