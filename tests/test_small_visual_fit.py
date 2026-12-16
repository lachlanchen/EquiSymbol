"""Real-width small writer, synthetic surfaces and a two-lane optimizer trial."""

from types import SimpleNamespace
import math
from time import perf_counter

import numpy as np
import pytest
import torch
from research.glyph_law.student import engine as f, fit, trial
from research.stream_legend import read, sha, write


def test_ceiling_and_duration():
    indices = trial.times()
    assert len(set(indices)) == trial.SPREAD and indices[0] == 0 and indices[-1] == f.STEPS - 1
    measured = {arm: dict(updates=trial.SPREAD, seconds=22.0) for arm in f.ARMS}
    assert trial.level(measured)
    measured["guided"]["seconds"] = 60.0
    assert not trial.level(measured)
    assert not trial.level(dict(solo=measured["solo"]))
    assert f.rates(math.ceil(0.03 * f.STEPS))["page"] == 0.0006
    assert f.rates(f.STEPS)["decoder"] == pytest.approx(0.08 * 0.0007)
    with pytest.raises(ValueError):
        f.rates(0)


def simulation(monkeypatch):
    torch.manual_seed(48305)
    bank = torch.randint(0, 256, (37729, 256), dtype=torch.uint8)

    def create(cert, device, guided):
        torch.manual_seed(12456)
        a = f.small.new_writer(bank)
        b = f.small.new_writer(bank).requires_grad_(False).eval() if guided else None
        return a, b

    def sample(data, k, lane):
        # Include a lift, a masked source, both controls and a padding row.
        g = torch.Generator().manual_seed(k * 2 + lane + 31283)
        pixels = torch.rand((3, 8, 384), generator=g)
        roles = torch.tensor(
            [[2, 0, 0, 0, 0, 0, 0, 3], [2, 3, 4, 16, 16, 16, 16, 16], [2, 16, 16, 16, 16, 16, 16, 16]]
        )
        events = torch.tensor([[0, 1, 0, 2, 5], [3, 4, 0, 0, 2], [5, 5, 5, 5, 5]])
        first = torch.zeros_like(events)
        last = torch.zeros_like(events)
        first[0, 1] = 1
        last[0, 1] = 4
        expected = torch.tensor([0, 260 + lane, 1500, 37728])
        drawn = torch.zeros((*events.shape, 256), dtype=torch.uint8)
        drawn[events == 0] = bank[expected]
        marks = f.learn.history(f.learn.as_bytes(pixels[..., 128:]), drawn, events, first, last, g)
        item = f.learn.Input(pixels, roles, marks, events, drawn.float() / 255, None, first, last)
        return item, torch.where(events.flatten() == 0)[0], expected, 9

    monkeypatch.setattr(f, "initialized", create)
    monkeypatch.setattr(f, "sample", sample)
    return SimpleNamespace(
        device="cpu", plan=SimpleNamespace(batch=np.array([(18,), (18,)], dtype=[("active", "i4")]))
    )


@pytest.mark.parametrize("arm", f.ARMS)
def test_optimizer_cursor_and_export(tmp_path, monkeypatch, arm):
    data = simulation(monkeypatch)
    worker = f.Trainer(data, {}, arm)
    initial = worker.initial
    assert initial["parameters"] == 4107678 and initial["paint"] == 193440
    a, n, d = worker.update(0)
    assert (n, d) == (18, 8)
    assert (a[1] > 0) == (arm == "guided")
    step = fit.summarize([a], n, d, 1, 0.1, arm)
    auth = dict(arm=arm, order="two-updates", initial=initial["state"], guided=arm == "guided")
    history = dict(done=1, curve=[step], sessions=[])
    here = tmp_path / "private" / arm
    here.mkdir(parents=True)
    cursor = fit.base.save(worker.net, worker.opt, here, auth, history)
    # This result is computed before any restore.
    direct = worker.update(1)[0]
    original = f.src.state(worker.net)
    del worker
    design = dict(updates=2, actions=36, requests=8)
    teacher = f.initialized({}, "cpu", True)[1]
    selected = f.src.state(teacher) if arm == "guided" else {}
    cert = dict(selected=selected)
    monkeypatch.setattr(f, "PROBE", tmp_path / "preflight.json")
    monkeypatch.setattr(f, "PUBLIC", tmp_path / "public")
    monkeypatch.setattr(f, "LOCAL", here.parent)
    write(f.PROBE, dict(design=design, original=cert, initial=initial))
    monkeypatch.setattr(f, "order", lambda: (data.plan, design))
    monkeypatch.setattr(f, "source", lambda: cert)
    monkeypatch.setattr(f.old, "admit", lambda owner: None)
    monkeypatch.setattr(f.old.Batches, "open", lambda *args: data)
    monkeypatch.setattr(fit, "contract", lambda arm, trial: auth)
    monkeypatch.setattr(fit, "energy", lambda gpus: {})
    monkeypatch.setattr(f.old, "limits", lambda now, maximum: dict(wall_seconds=0.1))
    monkeypatch.setattr(fit.base, "INTERVAL", 1)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    fit.execute(SimpleNamespace(gpus=[], device="cpu"), perf_counter(), arm, "fixture", cursor)
    card = read(f.PUBLIC / arm / "fit.json")
    assert card["variant"] == original and card["updates"] == 2
    assert card["draws"] == card["checked_pixels"] == 16 and card["active"] == 36
    assert card["weights"] == sha(here / "writer.safetensors")
    assert not card["deployment_teacher"]
    state = f.small.new_writer(teacher.paint.bank)
    state.load_state_dict(fit.load_file(str(here / "writer.safetensors")), strict=True)
    assert f.src.state(state) == original
    last = read(f.PUBLIC / arm / "curve.json")[-1]
    assert last["supervised"] == float(direct[0]) and last["hint"] == float(direct[1])
    with pytest.raises(FileExistsError):
        fit.execute(SimpleNamespace(gpus=[], device="cpu"), perf_counter(), arm, "fixture", cursor)
