"""Matched hidden-view learning. Only the ordinary role selector is exported."""

import sys
import numpy as np
from safetensors.torch import load, save
import torch
from torch.nn import functional as F

from research import stream_runtime
from research.amount_reader import teach as old, fit
from research.detector_transfer import teachers
from research.follow_ink import machine
from equisymbol.visual_dialogue import amount_lens as m, occupancy
from . import study as t, geometry as g, teach
from .study import c, prev


def supervised(logits, local, y, fields):
    ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    cost = 1 + (y > 0).float()
    role = (cost * ce).sum() / cost.sum()
    raw = F.cross_entropy(local.transpose(1, 2), fields, reduction="none")
    factor = 1 + 3 * (fields > 0)
    return role, (raw * factor).sum() / factor.sum()


def course(arm, x, p, a, rows, targets):
    boxes, category = old.index(rows, x.device)
    y, assignment = old.targets(boxes, category, p)
    assert occupancy.legal(y).all().item()
    audits = torch.zeros((4, 2), device=x.device, dtype=torch.int64)
    step = 0

    def batch(net, ids):
        nonlocal step
        region, where, attributes = fit.neighbours(x[ids], p[ids], a[ids])
        holes = torch.rand(where.shape[:2], device=x.device) < 1 / 3
        # Position-weighted checksums for the common mask sequence.
        rates = holes.long() * torch.arange(
            1, holes.numel() + 1, device=x.device
        ).view_as(holes)
        audits[step % 4] += torch.stack((holes.sum(), rates.sum() * (step + 1)))
        step += 1
        role, subject, guess = net(region, where, attributes, holes)
        primary, local = supervised(role, subject, y[ids], assignment[ids])
        paired = targets[ids]
        if arm == "other":
            paired = paired.roll(-1, 0)
        extra = g.auxiliary(guess, paired, holes)
        total = primary + 0.25 * local + (0.0 if arm == "plain" else 0.25) * extra
        hit = (role.detach().argmax(2) == y[ids]).float().mean()
        return total, torch.stack([primary, local, extra, hit])

    details = dict(
        detail_fields=["weighted_choice", "local", "prediction", "train_hit"],
        labels=c.digest(y.cpu().numpy().tobytes() + assignment.cpu().numpy().tobytes()),
        supervised=int((y > 0).sum()),
    )
    return batch, details, audits


def match(a, b):
    for key in (
        "target",
        "draws",
        "inputs",
        "parameters",
        "masks",
        "init",
        "steps",
        "images",
        "plan",
        "reader_init",
    ):
        if a[key] != b[key]:
            raise ArithmeticError("Paired course mismatch in " + key)


def main(arm, pin, *comparators):
    assert arm in t.FIT
    n = t.FIT.index(arm)
    assert len(comparators) == n
    tick, b = t.begin(
        arm,
        t.path("target"),
        t.R / "fit.py",
        t.R / "teach.py",
        *(t.path(a) for a in t.FIT[:n]),
        gpu=True,
    )
    history = [t.read(k, sha) for k, sha in zip(t.FIT[:n], comparators)]
    teachers.configure()
    actual = t.read("target", pin)
    with stream_runtime.job(t.FRACTION) as job:
        assert job.gpus == (0,)
        start = machine.sample(0)
        x, p, a, rows, bindings = teach.inputs(job.device)
        z = torch.from_numpy(np.load(t.file(actual, t.REF), allow_pickle=False)).to(
            job.device
        )
        batch, desc, audits = course(arm, x, p, a, rows, z)
        torch.manual_seed(prev.SEED)
        net = g.Predict().train().to(job.device, memory_format=torch.channels_last)
        initial = old.fingerprint(net.reader)
        outside, _ = prev.read(
            "assign-outside", prev.read("emit", t.BASE)[0]["fits"][-1]
        )
        assert initial == outside["init"]
        payload, record = fit.learn(
            "independent", net, job, batch, len(x), desc, fit.CONFIG["independent"]
        )
        torch.cuda.synchronize()
        assert record["draws"] == outside["draws"] and record["steps"] == 3600
        record.update(target=pin, reader_init=initial, masks=audits.tolist())
        for other in history:
            match(other, record)
        gpu = job.usage()
        end = machine.sample(0)
    state = load(payload)
    slim = {k[7:]: v for k, v in state.items() if k.startswith("reader.")}
    plain = m.Allocation()
    plain.load_state_dict(slim, strict=True)
    name = t.weight(arm)
    pin_w = c.install(t.W / name, lambda fd: fd.write(save(slim)))
    t.publish(
        arm,
        tick,
        b | bindings | c.pins((prev.path("assign-outside"), prev.path("emit"))),
        (name,),
        **record,
        gpu=gpu,
        energy=[start, end],
        board_j=machine.consumed(start, end),
        weights=pin_w,
        trainable_export=sum(p.numel() for p in plain.parameters()),
        comparators=list(comparators),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
