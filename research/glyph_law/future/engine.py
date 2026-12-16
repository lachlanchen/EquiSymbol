"""Predict a future change on the actual visual language writer."""

from __future__ import annotations
from copy import deepcopy
from hashlib import sha256
from math import cos, ceil, pi

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn

from equisymbol.horizon import Horizon
from radial.glyph_law import Shared
from research.glyph_law import engine as old, emit, inputs as src
from research.glyph_law.engine import learn, sched
from research.stream_legend import read, sha

PROTOCOL = "a6d4283ee0c4b91d9b4432cdaa4706495037dfc398d1475d8c0e26227fce25a7"
PUBLIC = src.PUBLIC / "future"
LOCAL = src.LOCAL / "future"
PROBE = PUBLIC / "trial.json"
RULE = PUBLIC / "protocol.md"
MODULES = (
    "equisymbol/horizon.py",
    "research/glyph_law/future/engine.py",
    "research/glyph_law/future/trial.py",
    "research/glyph_law/fit.py",
    "research/glyph_law/emit.py",
)
SEED = 8125931
STAGE = 45147
COUNTS = (STAGE, 30098, 15049)
ARMS = Horizon.modes


def pins():
    return dict(old.pins(), **{k: sha(k) for k in MODULES})


def order(n):
    if n not in COUNTS:
        raise ValueError("Unregistered exposure level")
    original = sched.stages()[0]
    assert len(original.batch) == STAGE
    idx = np.random.Generator(np.random.PCG64(SEED)).permutation(STAGE)[:n]
    schedule = original.subset(idx)
    h = sha256(schedule.rows.tobytes())
    h.update(schedule.batch.tobytes())
    return schedule, dict(
        schedule.describe(), ordered=h.hexdigest(), seed=SEED, offset=src.OFFSET + STAGE
    )


def source(pin):
    if not __debug__ or sha(RULE) != PROTOCOL:
        raise ValueError("Register the forecasting intervention before training")
    digest = emit.validated("shared", pin)
    rec = read(src.PUBLIC / "shared/fit.json")
    assert rec["active"] == 634132504 and rec["draws"] == 564935430 and rec["updates"] == STAGE
    return dict(parent=pin, initial=digest, variant=rec["variant"])


def initialized(cert, device):
    path = src.LOCAL / "shared/writer.safetensors"
    assert sha(path) == cert["initial"]
    student = learn.pen.Writer(canvas=Shared(src.pictures()))
    student.load_state_dict(load_file(str(path)), strict=True)
    assert src.state(student) == cert["variant"]
    torch.manual_seed(SEED)
    projection = Horizon(student.cfg.width, horizon=8)
    return (
        nn.ModuleDict(dict(student=student, predict=projection)).to(device).requires_grad_(True).train()
    )


def launch_lr(step, total):
    if not 1 <= step <= total:
        raise ValueError("Invalid action index")
    warm = ceil(0.03 * total)
    scale = step / warm if step <= warm else 0.54 + 0.46 * cos(pi * (step - warm) / (total - warm))
    return dict(page=1.5e-5 * scale, decoder=9e-5 * scale, paint=1.8e-4 * scale, predict=0.0005 * scale)


@torch.no_grad()
def intact(teacher, b):
    """Clean teacher picture summaries, preserving widths, roles and lifted intervals."""
    stamp = learn.as_bytes(b.pixels[..., 128:])
    history = learn.history(stamp, learn.as_bytes(b.ink), b.event, b.first, b.last)
    states, _ = teacher.decode(teacher.encode(b.pixels, b.roles), history)
    return states


def objective(net, teacher, arm, b, index, truth):
    # Reuse the entire original supervised path, including the physical identity check.
    target = intact(teacher, b)
    states = []
    handle = net.student.norm.register_forward_hook(lambda _m, _a, h: states.append(h))
    try:
        main = old.categorical(net.student, b, index, truth)
    finally:
        handle.remove()
    (online,) = states
    extra = net.predict(online, target, b.event != learn.pen.IGNORE, mode=arm)
    return main, extra


def arithmetic(events):
    """Count targets before doing any optimization, retaining a zero-action padding row."""
    good = events != learn.pen.IGNORE
    if np.any(good[:, 1:] & ~good[:, :-1]):
        raise ValueError("Internal gap in a supervised program")
    n = np.maximum(0, good.sum(axis=1) - 8)
    return (
        int(good.sum()),
        int(np.count_nonzero(events == learn.pen.DRAW)),
        int(n.sum()),
        int(n[n > 1].sum()),
    )


def census(archive, plan):
    total = np.zeros(4, dtype=np.int64)
    for k, row in enumerate(plan.batch):
        start = int(total[0])
        for lane in (0, 1):
            _, y = archive.pack(plan, k, lane)
            total += arithmetic(y[:, :, 0])
        assert total[0] - start == row["active"]
    if len(plan.batch) == STAGE:
        assert total[1] == 564935430
    return dict(zip(("active", "draws", "eligible", "rotatable"), map(int, total), strict=True))


class Trainer:
    def __init__(self, data, cert, arm):
        if arm not in ARMS:
            raise ValueError("Select a forecast condition")
        self.arm, self.data = arm, data
        self.net = initialized(cert, data.device)
        self.teacher = deepcopy(self.net.student).eval().requires_grad_(False)
        self.opt = learn.optimizer(self.net.student, True)
        for decay in (True, False):
            self.opt.add_param_group(
                dict(
                    params=[p for p in self.net.predict.parameters() if (p.ndim >= 2) == decay],
                    kind="predict",
                    weight_decay=0.08 if decay else 0.0,
                )
            )

    def update(self, k):
        data = self.data
        n = int(data.plan.batch[k]["active"])
        assert n > 0
        speed = launch_lr(k + 1, len(data.plan.batch))
        for group in self.opt.param_groups:
            group["lr"] = speed[group["kind"]]
        self.opt.zero_grad(set_to_none=True)
        count = draw = 0
        stats = 0
        for lane in (0, 1):
            x, y = data.archive.pack(data.plan, k, lane)
            seed = sched.SEED + 2 * (src.OFFSET + STAGE + k + 1) + lane
            b = learn.observe(x, y, data.views, seed, training=True)
            events = y[:, :, 0].reshape(-1)
            count += int(np.count_nonzero(events != learn.pen.IGNORE))
            pos = np.flatnonzero(events == learn.pen.DRAW)
            draw += len(pos)
            labels = data.labels[y[:, :, 1].reshape(-1)[pos]]
            assert np.all(labels >= 0)
            index = torch.from_numpy(pos).to(data.device, non_blocking=True)
            truth = torch.from_numpy(labels.astype(np.int64)).to(data.device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, aux = objective(self.net, self.teacher, self.arm, b, index, truth)
                value = loss + 0.5 * aux.distance
            (value * (1.0 / n)).backward()
            stats = (
                stats
                + torch.stack([loss.detach(), aux.distance.detach(), aux.count, aux.moved]).double()
            )
            del value, loss, aux, b
        assert count == n
        norms = torch.stack(
            [
                torch.nn.utils.clip_grad_norm_(p.parameters(), 1.0, foreach=True)
                for p in (self.net.student, self.net.predict)
            ]
        )
        report = torch.cat([stats, norms.double()])
        torch._assert_async(torch.isfinite(report).all(), "Nonfinite objective, gradient or count")
        self.opt.step()
        return report, n, draw
