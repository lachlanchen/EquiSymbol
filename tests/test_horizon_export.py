"""Reach the actual terminal serializer after an optimizer step on CPU."""

from copy import deepcopy
from types import SimpleNamespace
from time import perf_counter
import numpy as np
import torch
from torch import nn
from research.glyph_law.future import fit
from research.stream_legend import read, sha, write


def test_terminal_update_keeps_preflight_metadata(tmp_path, monkeypatch):
    f = fit.f
    student = nn.Linear(4, 3)
    student.paint = nn.Linear(3, 4)
    teacher = deepcopy(student).requires_grad_(False)
    head = nn.Linear(3, 4)
    training = nn.ModuleDict(dict(student=student, predict=head))
    state = f.src.state(teacher)
    count = dict(active=12, draws=9, eligible=4, rotatable=4)
    opt = torch.optim.AdamW(training.parameters(), lr=0.01)
    plan = SimpleNamespace(batch=np.array([(12,)], dtype=[("active", "i4")]))
    design = dict(updates=1, counts=count)
    pin = dict(arm="ahead", order="fixture", initial_predictor=f.src.state_hash(head))

    class Trainer:
        def __init__(self, *args):
            self.net = training
            self.teacher = teacher
            self.opt = opt

        def update(self, k):
            assert k == 0
            loss = sum(p.square().sum() for p in self.net.parameters())
            loss.backward()
            self.opt.step()
            return torch.tensor([loss.item(), 1.0, 4.0, 0.0, 0.1, 0.4]), 12, 9

    monkeypatch.setattr(f, "PROBE", tmp_path / "probe.json")
    monkeypatch.setattr(f, "LOCAL", tmp_path / "private")
    monkeypatch.setattr(f, "PUBLIC", tmp_path / "public")
    write(f.PROBE, dict(selected=design, original=dict(variant=state)))
    monkeypatch.setattr(f, "Trainer", Trainer)
    monkeypatch.setattr(f, "order", lambda n: (plan, design))
    monkeypatch.setattr(f.old, "admit", lambda owner: None)
    monkeypatch.setattr(f.old.Batches, "open", lambda *args: None)
    monkeypatch.setattr(fit, "energy", lambda cards: {})
    monkeypatch.setattr(fit.base, "snapshot", lambda *args: None)
    monkeypatch.setattr(fit, "contract", lambda arm, trial: pin)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    fit.execute(SimpleNamespace(device="cpu", gpus=[]), perf_counter(), "ahead", "trial")
    card = read(f.PUBLIC / "ahead/fit.json")
    assert card["weights"] == sha(f.LOCAL / "ahead/writer.safetensors")
    assert card["variant"] == f.src.state(student) != state
    assert card["predictor"]["retained_for_inference"] is False
    assert not any(
        k.startswith("predict.") for k in fit.load_file(str(f.LOCAL / "ahead/writer.safetensors"))
    )
    assert card["updates"] == 1 and card["checked_pixels"] == 9
