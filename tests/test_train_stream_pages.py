import torch
from torch import nn
import pytest
from research import train_stream_pages as train
from research.stream_legend import read


def test_rate_behavior():
    n = 45056
    assert train.rate(1, n) == train.LR / train.WARM
    assert train.rate(train.WARM, n) == train.LR
    assert train.rate(n, n) == pytest.approx(train.LR * 0.08)
    with pytest.raises(ValueError):
        train.rate(n + 1, n)


def test_checkpoint_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "FOLDER", tmp_path)
    monkeypatch.setattr(train, "CURRENT", tmp_path / "current.json")

    def init():
        m = nn.Linear(10, 11)
        return m, torch.optim.AdamW(m.parameters())

    m, opt = init()
    x = torch.randn(4, 10)

    def step(model, optim):
        optim.zero_grad()
        model(x).sum().backward()
        optim.step()

    state = train.restore(m, opt, "ok", 5000)
    for n in (2048, 4096, 5000):
        step(m, opt)
        state["step"] = n
        train.save(m, opt, state)
        assert len(list(tmp_path.glob("recovery-*"))) == 1
        orig = train.state_hash(m)
        with pytest.raises(ValueError):
            train.restore(m, opt, "wrong", 5000)
        other, o = init()
        assert train.restore(other, o, "ok", 5000) == state
        assert train.state_hash(other) == orig
        step(m, opt)
        step(other, o)
        assert train.state_hash(m) == train.state_hash(other)
        with pytest.raises(ValueError):
            train.save(m, opt, state)
    data = read(train.CURRENT)
    p = train.directory(data["step"]) / "recovery.pt"
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError):
        train.restore(m, opt, "ok", 5000)
