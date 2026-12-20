from pathlib import Path

import pytest
import torch

from research.visual_dialogue import fit, learn


def test_checkpoint(tmp_path):
    p = tmp_path / "run"
    layer = torch.nn.Linear(4, 5)
    op = torch.optim.AdamW(layer.parameters())
    X = torch.arange(4).float()
    layer(X).sum().backward()
    op.step()
    op.zero_grad(set_to_none=True)
    status = [{"step": i + 1} for i in range(fit.BEAT)]
    key = learn.digest(layer.state_dict())
    fit.checkpoint(layer, op, status, [], p, "stamp")
    layer(X).sum().backward()
    op.step()
    next_key = learn.digest(layer.state_dict())
    with pytest.raises(ValueError):
        fit.restore(layer, op, p, "another arm")
    trace, _ = fit.restore(layer, op, p, "stamp")
    assert status == trace and key == learn.digest(layer.state_dict()) != next_key
    op.zero_grad(set_to_none=True)
    layer(X).sum().backward()
    op.step()
    assert learn.digest(layer.state_dict()) == next_key
    assert [Path(q) for q in tmp_path.iterdir()] == [p]


def test_reporting():
    rows = [
        dict(
            step=i,
            norm=1.1,
            labels=3 + i % 2,
            token_nats=1.0 + i % 2,
            ce=2.0,
            contrast=1.2,
            signal=2.0,
            lr=learn.rate(i),
        )
        for i in range(1, 2049)
    ]
    fit.audit(rows, range(2048))
    report = fit.regroup(rows)
    assert len(report) == 16 and report[0]["clipped"] == 128
    assert report[0]["nats_per_position"] == pytest.approx(11 / 7)
    rows[-1]["step"] -= 1
    with pytest.raises(ValueError):
        fit.audit(rows, range(2048))
    with pytest.raises(ValueError):
        fit.files("untouched")
