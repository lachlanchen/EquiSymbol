import hashlib

import numpy as np
import pytest
import torch

from radial.ilm import singles
from radial import stream_visible_reply as vis
from research import train_ilm_singles as adapt
from research.stream_visible_training import Input, history


def test_singleton_matches_only_current_row_and_earliest_address():
    x = np.array([[10, 4, 9, 8, 4, 6], [2, 17, 9, 8, 10, 4]], dtype=np.int32)
    y = np.array(
        [[[0, 4, 0, 0], [0, 17, 0, 0], [1, 0, 2, 3], [2, 0, 0, 0], [5, 0, 0, 0]]] * 2, dtype=np.int32
    )
    new, m = singles.relabel(x, y)
    assert list(y[0, 0]) == [0, 4, 0, 0]
    assert m.tolist() == [[True, False, False, False, False], [True, True, False, False, False]]
    assert new[0, 0].tolist() == [1, 0, 1, 1] and new[1, 0].tolist() == [1, 0, 5, 5]
    assert new[1, 1].tolist() == [1, 0, 1, 1]
    assert np.array_equal(new[~m], y[~m])
    assert not singles.relabel(x, new)[1].any()
    with pytest.raises(ValueError):
        singles.relabel(x[:1], y)


def test_decision_objective_and_export(tmp_path):
    torch.manual_seed(35)
    model = vis.Writer().eval().requires_grad_(False)
    for p in singles.named(model).values():
        p.requires_grad_(True)
    pixels = torch.rand(2, 8, vis.EYE)
    roles = torch.tensor([[2, 3, 0, 0, 0, 0, 1, 4], [2, 3, 0, 0, 1, 4, 16, 16]])
    notes = torch.tensor([[0, 1, 0, 2], [1, 1, 2, 5]])
    starts = torch.tensor([[0, 2, 0, 0], [3, 2, 0, 0]])
    ends = starts.clone()
    ends[0, 1] = 4
    memory = history(
        (pixels[..., 128:] * 255).byte(), torch.zeros(2, 4, 256, dtype=torch.uint8), notes, starts, ends
    )
    batch = Input(pixels, roles, memory, notes, torch.empty(0), torch.empty(0), starts, ends)
    loss, measure = singles.score(model, batch)
    assert measure[:2].tolist() == [7, 3]
    loss.backward()
    with torch.no_grad():
        gate, _, a, b = model(pixels, roles, memory, starts)
        form = torch.nn.functional.cross_entropy
        expected = (
            form(gate[notes != 5], notes[notes != 5], reduction="sum")
            + form(a[notes == 1], starts[notes == 1], reduction="sum")
            + form(b[notes == 1], ends[notes == 1], reduction="sum")
        ) / 7
        torch.testing.assert_close(expected, loss)
        assert all((p.grad is not None) == p.requires_grad for p in model.parameters())
        assert all(torch.isfinite(p.grad).all() for p in singles.named(model).values())
        bits = singles.exported(model)
        f = tmp_path / "heads.safetensors"
        f.write_bytes(bits)
        model.choose.weight.zero_()
        assert bits != singles.exported(model)
        with pytest.raises(ValueError):
            singles.apply(model, f, "0" * 64)
        singles.apply(model, f, hashlib.sha256(bits).hexdigest())
        assert bits == singles.exported(model)


def test_schedule_reproducible():
    x = np.ones((1027, 10), dtype="<u4")
    x[:, 8] = np.arange(len(x)) + 1
    for epoch in range(3):
        a = adapt.buckets(x, epoch)
        assert adapt.digest(a) == adapt.digest(adapt.buckets(x, epoch))
        assert np.array_equal(np.sort(np.concatenate([q for _, _, q in a])), np.arange(len(x)))
        assert all(s >= max(x[i, 8]) and t >= max(x[i, 0]) for s, t, i in a)
    assert adapt.digest(a) != adapt.digest(adapt.buckets(x, 0))
    assert adapt.rate(300, 300) == pytest.approx(0.0003 * 0.08)
