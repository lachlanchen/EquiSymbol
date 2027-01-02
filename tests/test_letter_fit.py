from pathlib import Path
import hashlib
import pytest
import numpy as np
from safetensors.torch import save
import torch
from research.letter_parts import learn, batch, draw
from equisymbol.letter_parts import alphabet as abc


def test_fixed_rates():
    assert learn.schedule(512) == 0.001
    assert learn.schedule(16384) == 0.00003
    assert learn.schedule(1) < learn.schedule(2)
    with pytest.raises(ValueError):
        learn.schedule(0)


def test_graph_can_receive_all_gradients(tmp_path):
    lr = 0.0005
    rnd = torch.Generator().manual_seed(12)
    x = torch.randint(0, 255, (2, 32, 224), dtype=torch.uint8, generator=rnd)
    y = torch.tensor([list(draw.DRAWN[5:29]), list(draw.DRAWN[35:59])])
    starts = []
    for variant in ("flat", "parts"):
        torch.manual_seed(learn.s.SEED)
        model = learn.eye.Eye(variant)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        starts.append(learn.stamp(model.stem))
        for _ in range(3):
            loss = learn.loss(model(x), y)
            assert torch.isfinite(loss)
            optimizer.zero_grad()
            loss.backward()
            assert all(
                t.grad is not None and torch.isfinite(t.grad).all()
                for t in model.parameters()
            )
            optimizer.step()
        assert learn.stamp(model.stem) != starts[-1]
        file = tmp_path / learn.release(variant)
        file.write_bytes(save(model.state_dict()))
        result = learn.cpu_check(variant, model, x, y, file)
        assert result["reopened"] and result["characters"] == 48
        wrong = "flat" if variant == "parts" else "parts"
        with pytest.raises(RuntimeError):
            learn.cpu_check(wrong, model, x, y, file)
    assert starts[0] == starts[1]


def test_corrupted_class_stops_before_training(monkeypatch):
    # A single withheld label in an otherwise covered course must block use.
    monkeypatch.setattr(draw, "STEPS", 1)
    p = np.zeros((1, draw.BATCH, 25), dtype="<u2")
    p[0, :, 0] = np.arange(draw.BATCH) % len(draw.r.TRAIN)
    p[0, :, 1:] = np.resize(draw.DRAWN, (draw.BATCH, 24))
    p[0, :, 1] = p[0, :, -1] = abc.IDS["x"]
    p[0, 20, 10] = abc.IDS["ü"]
    with pytest.raises(ValueError):
        batch.verify({}, p)


def test_methods_bound():
    for file in learn.sources():
        assert Path(file).is_file()
    assert (
        hashlib.sha256((learn.s.A / "training.md").read_bytes()).hexdigest()
        == learn.POLICY
    )
