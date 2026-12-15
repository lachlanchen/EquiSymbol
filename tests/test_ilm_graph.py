"""Device-independent rules for the fixed-buffer visual retriever."""

import torch
import numpy as np
import pytest
from radial.ilm.graph_lookup import Lookup


def identity(masks):
    return masks.float().flatten(1)


def test_first_tie_padding_and_retained_address():
    keys = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    x = torch.tensor([[[1, 0]], [[1, 1]], [[0, 2]]], dtype=torch.uint8)
    layer = Lookup(identity, keys, shape=(1, 2), batch=2)
    ids = layer(x)
    keys.zero_()
    assert layer(x.flip(0)).tolist() == [0, 0, 1]
    assert layer(x[0:0]).shape == (0,)
    assert ids.tolist() == [1, 0, 0]


def test_center_and_dimensions():
    c = torch.tensor([[3.0, 0.0]])
    layer = Lookup(identity, torch.eye(2), shape=(1, 2), batch=1, center=c)
    c.fill_(0)
    x = torch.tensor([[[3, 1]]], dtype=torch.uint8)
    assert layer(x).item() == 1
    for bad in (x.float(), x.expand(1, 2, 2), x[0]):
        with pytest.raises(ValueError):
            layer(bad)
    with pytest.raises(ValueError):
        Lookup(identity, torch.eye(3), shape=(1, 2))(x)


def test_invalid_key_settings():
    for value in (
        torch.zeros((1, 2)),
        torch.eye(2).double(),
        torch.empty(0, 2),
        torch.tensor([[float("nan")]]),
    ):
        with pytest.raises(ValueError):
            Lookup(identity, value)
    for kwargs in (dict(center=torch.zeros(2)), dict(batch=0), dict(shape=(0, 2)), dict(graph=True)):
        with pytest.raises(ValueError):
            Lookup(identity, torch.eye(2), **kwargs)


def test_panel_addresses_and_timing(tmp_path, monkeypatch):
    from research import graph_ilm_hands as a, check_ilm_graph as checker

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    obs = torch.tensor([[[1, 2]], [[3, 0]]] * 32, dtype=torch.uint8)
    tasks = {key: Lookup(identity, torch.eye(2), batch=1, shape=(1, 2)) for key in a.combos()}
    result = a.test_panel(obs, tasks, "single", tmp_path)
    assert len(result["schedule"]) == 5 and len({tuple(v) for v in result["schedule"]}) == 5
    assert len(list(tmp_path.iterdir())) == 6
    for p in tmp_path.iterdir():
        assert np.load(p).tolist() == [1, 0] * 32
    assert (
        checker.timing(dict(timings=dict(single=result)))["single"]["arms"]["qwen"]["fastest_qwen_ratio"]
        == 1
    )


def test_ground_truth_absence_never_adds_credit():
    from research.check_ilm_graph import delta

    a, b, truth = map(np.array, ([1, 1, -1, 3, -2], [0, 1, -1, 4, -2], [1, 1, -1, 4, 2]))
    stats = delta(a, b, truth)
    assert stats["correct"] == stats["comparator"] == 2
    assert stats["gains"] == stats["losses"] == 1 and stats["changed"] == 2
