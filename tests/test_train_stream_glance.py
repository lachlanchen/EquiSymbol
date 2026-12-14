"""Replay interruption and verify the small-model identity without GPU use."""

import torch
import pytest
from research import train_stream_glance as training
from research.stream_glance_lesson import make, setup


def test_recovery_with_optimizer_and_random_variates(tmp_path):
    a = make("fresh", "find")
    opt = setup(a, "find", "cpu")
    x = torch.randn(2, 64)
    a.ends(x).sum().backward()
    opt.step()
    meta = {"method": "tiny", "pin": "1" * 64}
    state = {"job": meta, "step": 1024, "history": [{"time": 123.25, "quality": 0.012}]}
    before = training.save(tmp_path, a, opt, state)
    signature = training.signature(a)
    answer = a.ends(x)
    opt.zero_grad(set_to_none=True)
    answer.sum().backward()
    opt.step()
    b = make("fresh", "find")
    other = setup(b, "find", "cpu")
    with pytest.raises(ValueError):
        training.resume(tmp_path, b, other, {**meta, "pin": "0" * 64})
    assert training.resume(tmp_path, b, other, meta) == state
    assert training.signature(b) == signature
    actual = b.ends(x)
    assert torch.equal(answer, actual)
    actual.sum().backward()
    other.step()
    assert training.signature(a) == training.signature(b)
    with pytest.raises(ValueError):
        training.save(tmp_path, b, other, state)
    after = training.save(tmp_path, b, other, dict(state, step=2048))
    assert not (tmp_path / before["file"]).exists()
    with (tmp_path / after["file"]).open("ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError):
        training.resume(tmp_path, b, other, meta)


def test_refuse_mismatched_stages():
    with pytest.raises(ValueError):
        training.paths("paint", "fresh")
    with pytest.raises(ValueError):
        training.paths("find", "teacher")
    with pytest.raises(ValueError):
        training.paths("control", "shift")
    assert training.paths("find", "shift")[0].name == "find-shift.json"
    assert make("shift", "paint").field.shape.shifts == (0, 2, 0)
    assert make("fixed", "paint").field.shape.shifts == (0, 0, 0)
