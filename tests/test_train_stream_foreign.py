"""Training checks that never access a fitted model or protected requests."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import torch

from research.train_stream_foreign import (
    ARMS,
    BLOCK,
    TASKS,
    Collection,
    learn_rate,
    make,
    step,
    cost,
    diagnosis,
)

helpers = run_path(str(Path(__file__).with_name("test_stream_foreign.py")))
language = helpers["language"]


def fake(size=32):
    data = Collection.__new__(Collection)
    data.part = "dev"
    data.rows = np.empty(size, dtype=[("task", "u1")] + [(x + "_answer", "u4") for x in ARMS])
    data.rows["task"] = np.arange(size) // 2 % len(TASKS)
    for arm in ARMS:
        data.rows[arm + "_answer"] = 3
    data.width = np.tile([9, 5], size // 2)
    data.cost = np.full(size, 3)
    data.sizes = np.stack([data.width] * 2)
    entries, bank = helpers["examples"]()
    by_arm = {"direct": entries, "handles": helpers["examples"](True)[0]}
    data.record = lambda j, arm: by_arm[arm][j % 2]
    return data, bank


def test_common_partition_and_learning_rate():
    d, _ = fake(BLOCK * 2)
    d.part = "fit"
    a = d.plan(256)
    b = d.plan(16)
    assert a["order"] == b["order"] and a["partition"] != b["partition"]
    assert a["updates"] == b["updates"] == len(d.rows) // 32
    assert np.array_equal(np.sort(d.order(), axis=None), np.arange(len(d.rows)))
    assert all(x["peak"] <= 16 for x in b["arms"].values())
    assert a["tasks"] == [2048] * 4
    assert d.plan(32, 65)["members"] == 65 * 32
    d.cost[:] = 180
    assert [len(p) for p in d.chunks([0, 1, 2, 3], 512)] == [1] * 4
    with pytest.raises(ValueError):
        list(d.chunks([0], 8))
    assert learn_rate(64, 96) == 0.0006 and learn_rate(96, 96) == pytest.approx(0.00006)
    with pytest.raises(ValueError):
        learn_rate(97, 96)


@pytest.mark.parametrize("arm", ARMS)
def test_real_hf_preflight_loss_cache_and_cpu_restore(language, arm):
    d, bank = fake()
    a, opt = make(language, bank, arm)
    rate = learn_rate(1, 96)
    warm = a.sign.detach().clone()
    ix = np.arange(4)
    obj, norm = step(a, opt, language, d, ix, bank, arm, rate, 18, diagnose=True)
    assert torch.isfinite(obj).all() and norm > 0 and obj.shape == (4,)
    assert not torch.equal(a.sign, warm)
    b, _ = make(language, bank, arm)
    b.load_state_dict(a.state_dict())
    detail = diagnosis(language, b, d, bank, arm)
    assert detail["cache"]["total"] == 24 and detail["cache"]["changed"] == 0
    assert detail["field_max_abs"] < 1e-5
    assert detail["interventions"] == (24 if arm == "direct" else 0)
    assert detail["records"] == 8 and len(set(detail["greedy"])) <= 2
    val = cost(language, b, d, bank, arm, 64)
    assert all(
        x["examples"] == 8 and 0 <= x["accuracy"] <= 1 and 0 < x["mean_nats"] for x in val.values()
    )
    assert all(p.grad is None for p in language.parameters())
