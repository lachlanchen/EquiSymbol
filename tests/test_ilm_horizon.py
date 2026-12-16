"""Causality and gradient checks separate from training or evaluation materials."""

from copy import deepcopy
import numpy as np
import pytest
import torch
from torch import nn
from equisymbol.horizon import Horizon, future_change
from radial.glyph_law import Shared
from research.glyph_law.future import engine as study, trial, fit
from research.glyph_law.engine import learn

p = learn.pen


def test_time_indices_are_per_sequence():
    torch.manual_seed(7)
    time = torch.arange(19)
    valid = time[None, :] < torch.tensor([0, 7, 8, 9, 10, 13, 19])[:, None]
    source = torch.randn(7, 19, 4, requires_grad=True)
    delta, mask, index = future_change(source, valid, horizon=8, displace=True)
    assert not delta.requires_grad
    for i, n in enumerate([0, 0, 0, 1, 2, 5, 11]):
        assert index[i, :n].tolist() == [(v + n // 2) % n for v in range(n)]
        assert mask[i].sum() == n
        for j in range(n):
            k = index[i, j]
            assert torch.equal(delta[i, j], source[i, k + 8] - source[i, k])
        assert (delta[i, n:] == 0).all() and (index[i, n:] == -1).all()


def test_short_empty_and_singleton():
    predictor = Horizon(12)
    for steps, count in [(1, 0), (7, 0), (8, 0), (9, 1)]:
        a = torch.randn(1, steps, 12, requires_grad=True)
        y = torch.ones_like(a, requires_grad=True)
        result = predictor(a, y, torch.ones((1, steps), dtype=torch.bool), mode="displaced")
        assert result.count == count and not result.moved and result.distance.item() == count
        result.distance.backward()
        assert y.grad is None and a.grad is not None and a.grad.abs().sum() == 0
        assert all(v.grad is not None for v in predictor.parameters())


def test_reject_gaps():
    x = torch.randn(1, 4, 2)
    with pytest.raises(ValueError):
        Horizon(2, horizon=False)
    with pytest.raises(RuntimeError, match="contiguous"):
        Horizon(2, horizon=1)(x, x, torch.tensor([[True, False, False, True]]))


def batch():
    torch.manual_seed(705)
    size = 2
    length = 13
    # 3-cell lifts and teacher stamps coexist. The shorter row has no eligible target.
    event = torch.tensor(
        [
            [p.DRAW, p.LIFT, p.DRAW, p.DRAW] * 3 + [p.HALT],
            [p.DRAW, p.DRAW, p.LIFT, p.HALT] + [p.IGNORE] * 9,
        ]
    )
    first = (event == p.LIFT).long()
    end = first * 3
    bank = torch.randint(256, (527, 256), dtype=torch.uint8)
    ids = torch.randint(527, (size, length))
    ids[0, 0] = 520
    src = torch.rand(size, 8, 384)
    ink = bank[ids]
    roles = torch.zeros(size, 8, dtype=torch.long)
    roles[:, 0] = 1
    stamps = learn.as_bytes(src[:, :, 128:])
    clean = learn.history(stamps, ink, event, first, end)
    # Replace just one earlier mark with white, leaving its supervised target unchanged.
    broken = clean.ink.clone()
    broken[0, 1] = 0
    b = learn.Input(src, roles, clean._replace(ink=broken), event, ink.float() / 255.0, None, first, end)
    assert clean.width[0, 2] == 3 and clean.width[1, 3] == 3 and not torch.equal(clean.ink, broken)
    cfg = p.Configuration(
        page=p.Page(channels=12, heads=2, hidden=56, depth=1, groups=10),
        heads=2,
        width=24,
        hidden=64,
        pointer=8,
        depth=2,
        groups=24,
        distance=8,
    )
    student = p.Writer(cfg, canvas=Shared(bank))
    control = deepcopy(student).eval().requires_grad_(False)
    model = nn.ModuleDict(dict(student=student, predict=Horizon(24)))
    chosen = event == p.DRAW
    return model, control, b, torch.where(chosen.flatten())[0], ids[chosen], clean


def test_only_teacher_sees_future():
    model, teacher, b, _, _, clean = batch()
    z = study.intact(teacher, b)
    z0 = teacher.decode(teacher.encode(b.pixels, b.roles), clean)[0]
    assert torch.equal(z, z0)
    ink = b.ink.clone()
    ink[0, 7] = 1.0 - ink[0, 7]
    z1 = study.intact(teacher, b._replace(ink=ink))
    torch.testing.assert_close(z1[0, :8], z[0, :8], atol=1.0e-6, rtol=1.0e-6)
    assert not torch.equal(z1[0, 8], z[0, 8])
    forward = model.student
    h = forward.decode(forward.encode(b.pixels, b.roles), b.history)[0]
    alt = clean.ink.clone()
    alt[:, :8] = b.history.ink[:, :8]
    alt[:, 8:] = 1 - alt[:, 8:]
    latter = forward.decode(forward.encode(b.pixels, b.roles), b.history._replace(ink=alt))[0]
    torch.testing.assert_close(h[:, :8], latter[:, :8], atol=1.0e-6, rtol=1.0e-6)


def test_supervision_and_gradient():
    net, teacher, b, index, y, _ = batch()
    assert study.arithmetic(b.event.numpy()) == (17, 11, 5, 5)
    baseline = study.old.categorical(net.student, b, index, y)
    baseline.backward()
    ref = {n: w.grad.clone() for n, w in net.student.named_parameters()}
    losses = {}
    for mode in Horizon.modes:
        net.zero_grad(set_to_none=True)
        main, aux = study.objective(net, teacher, mode, b, index, y)
        assert main == baseline and aux.count == 5 and aux.moved == 5 * int(mode == "displaced")
        (main + 0.5 * aux.distance).backward()
        losses[mode] = aux.distance.item()
        same = all(torch.equal(v.grad, ref[n]) for n, v in net.student.named_parameters())
        assert same == (mode == "detached")
        assert all(w.grad is None for w in teacher.parameters())
        assert all(w.grad.abs().sum() > 0 for w in net.predict.parameters())
        assert torch.equal(net.student.paint.root.weight.grad, ref["paint.root.weight"])
    assert losses["detached"] == losses["ahead"] != losses["displaced"]
    with pytest.raises(ValueError):
        study.arithmetic(np.array([[p.IGNORE, p.HALT]]))
    with pytest.raises(RuntimeError, match="Teacher image"):
        study.objective(net, teacher, "ahead", b, index, (y + 1) % 527)


def test_preflight_timing_rule():
    assert trial.level(0.12) == 45147
    assert trial.level(0.16) == 30098
    assert trial.level(0.29) == 15049
    assert trial.level(0.44) is None
    for invalid in [0, -1, float("inf"), float("nan")]:
        with pytest.raises(ValueError):
            trial.level(invalid)
    for n in study.COUNTS:
        at = study.launch_lr(n, n)
        assert at["paint"] == pytest.approx(0.00018 * 0.08)
    assert study.PROTOCOL == study.sha(study.RULE)


def test_counts_and_motion():
    from types import SimpleNamespace

    sample = [torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 1.0]), torch.tensor([4.0, 2.0, 3.0, 3.0, 0.2, 2.0])]
    log = fit.summarize(sample, 7, 2, 2, 1.0)
    assert log["mean"] == 5 / 7 and log["weighted"] == 6 / 7 and log["eligible"] == 3
    plan = SimpleNamespace(batch=np.array([(1,), (6,)], dtype=[("active", "i4")]))
    expected = dict(active=7, draws=2, eligible=3, rotatable=3)
    h = dict(curve=[log], done=2)
    assert fit.counts(h, plan, expected, "displaced")["predictor_clip_events"] == 1
    with pytest.raises(AssertionError):
        fit.counts(h, plan, expected, "ahead")


def test_checkpoint_includes_chain_and_predictor(tmp_path):
    from research.glyph_law import fit as base

    m, _, b, keys, y, _ = batch()
    opt = torch.optim.AdamW(m.parameters(), lr=0.03)
    loss, aux = study.objective(m, deepcopy(m.student), "ahead", b, keys, y)
    (loss + 0.5 * aux.distance).backward()
    opt.step()
    hold = study.src.state_hash(m)
    auth = dict(arm="ahead")
    cursor = base.save(m, opt, tmp_path, auth, dict(done=2, curve=[dict(step=2)]))
    opt.step()
    assert study.src.state_hash(m) != hold
    history = base.restore(m, opt, tmp_path, auth, cursor)
    assert history["done"] == 2 and study.src.state_hash(m) == hold
    assert all(z["step"].item() == 1 for z in opt.state.values())
