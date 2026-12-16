"""Complete visual supervision, with optional class and representation transfer."""

from __future__ import annotations
from hashlib import sha256
from math import ceil, cos, pi
from typing import NamedTuple

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from equisymbol.partition import PartitionTutor
from radial.ilm import small_pen as small
from research.glyph_law import engine as old, emit, inputs as src
from research.glyph_law.engine import learn, sched
from research.glyph_law.student import reserve
from research.stream_legend import sha, read

PUBLIC = reserve.PUBLIC
LOCAL = reserve.LOCAL
PROTOCOL = reserve.PROTOCOL
PANEL = "52bc1e32df961c09889a592e9106430c49a4796b18f9061a4d4dadc826148cca"
PROBE = PUBLIC / "trial.json"
SEED = 8126001
ARMS = small.ARMS
STEPS = 165707
AUDIT = PUBLIC / "transfer.json"
MODULES = (
    "radial/ilm/small_pen.py",
    "equisymbol/partition.py",
    "research/glyph_law/fit.py",
    "research/glyph_law/emit.py",
    "research/glyph_law/student/engine.py",
    "research/glyph_law/student/reserve.py",
)


def pins():
    return dict(old.pins(), **{p: sha(p) for p in MODULES})


def order():
    plan = sched.merge(sched.stages())
    stat = plan.describe()
    assert (stat["updates"], stat["requests"], stat["actions"]) == (STEPS, 34164584, 2004016578)
    digest = sha256(plan.rows.tobytes())
    digest.update(plan.batch.tobytes())
    return plan, dict(stat, ordered=digest.hexdigest(), stress=src.stressful(plan))


def source():
    if not __debug__ or sha(reserve.RULE) != PROTOCOL or PROTOCOL != small.PROTOCOL:
        raise RuntimeError("Verify the protocol before training")
    assert sha(src.INPUTS) == old.SOURCE
    src.authenticate()
    reserve.verify(PANEL)
    assert emit.validated("shared", small.TEACHER) == small.WEIGHTS
    state = read(src.PUBLIC / "shared/fit.json")["variant"]
    assert state["parameters"] == 54683238 and state["paint"] == small.PEN
    return dict(
        parent=small.TEACHER,
        weights=small.WEIGHTS,
        selected=state,
        inventory=src.BANK,
        additional=PANEL,
        batches=src.BATCHES,
        source=old.SOURCE,
    )


def initialized(cert, device, guided):
    path = src.LOCAL / "shared/writer.safetensors"
    assert sha(path) == cert["weights"] == small.WEIGHTS
    bank = src.pictures()
    torch.manual_seed(SEED)
    net = small.new_writer(bank)
    state = load_file(str(path))
    pen = {n.removeprefix("paint."): v for n, v in state.items() if n.startswith("paint.")}
    net.paint.load_state_dict(pen, strict=True)
    assert net.sizes()["total"] == small.PARAMETERS and net.sizes()["paint"] == small.PEN
    teacher = None
    if guided:
        teacher = learn.pen.Writer(canvas=small.model.glyph_law.Shared(bank))
        teacher.load_state_dict(state, strict=True)
        assert src.state(teacher) == cert["selected"]
        teacher = teacher.requires_grad_(False).eval().to(device)
    return net.to(device).train(), teacher


def rates(step, total=STEPS):
    if not 1 <= step <= total:
        raise ValueError("Invalid update")
    warm = ceil(0.03 * total)
    scale = step / warm if step <= warm else 0.54 + 0.46 * cos(pi * (step - warm) / (total - warm))
    return dict(page=0.0006 * scale, decoder=0.0007 * scale, paint=0.00016 * scale)


class Prediction(NamedTuple):
    visible: torch.Tensor
    valid: torch.Tensor
    gate: torch.Tensor
    start: torch.Tensor
    stop: torch.Tensor
    hidden: torch.Tensor


def logits(net, b, index, *, clean=False):
    history = b.history
    if clean:
        stamp = learn.as_bytes(b.pixels[..., 128:])
        history = learn.history(stamp, learn.as_bytes(b.ink), b.event, b.first, b.last)
    page = net.encode(b.pixels, b.roles)
    h, _ = net.decode(page, history)
    gate = net.verbs(page, h)
    start = net.starts(page, h)
    stop = net.stops(page, h, b.first)
    hidden = net.stroke(h).flatten(0, 1).index_select(0, index)
    return Prediction(page.visible, page.valid, gate, start, stop, hidden)


def soft(a, t):
    return -(t.float().softmax(-1) * a.float().log_softmax(-1)).sum(-1)


def distance(a, t):
    return 1.0 - F.cosine_similarity(a.float(), t.float(), dim=-1, eps=1e-7)


def guided_loss(student, teacher, tutor, b, index, truth, rng):
    with torch.no_grad():
        t = logits(teacher, b, index, clean=True)
    a = logits(student, b, index)
    good = b.event != learn.pen.IGNORE
    weight = (
        torch.where((b.event == learn.pen.FIND) | (b.event == learn.pen.BREAK), learn.LOOKUP, 1.0) * good
    )
    pointing = learn.LIFT * (b.event == learn.pen.LIFT)
    expected = learn.as_bytes(b.ink.flatten(0, 1).index_select(0, index))
    torch._assert_async((student.paint.bank.index_select(0, truth) == expected).all(), "Wrong drawing")
    terms = tutor(a.hidden, t.hidden, truth, generator=rng)
    hard = (
        learn.cross(a.gate, b.event.masked_fill(~good, 0)) * weight
        + (learn.cross(a.start, b.first) + learn.cross(a.stop, b.last)) * pointing
    ).sum() + terms.supervised.sum()
    hint = (
        soft(a.gate, t.gate) * weight + (soft(a.start, t.start) + soft(a.stop, t.stop)) * pointing
    ).sum() + terms.transferred.sum()
    visual = distance(a.hidden, t.hidden).sum()
    context = (distance(a.visible, t.visible) * a.valid).sum(1) / a.valid.sum(1).clamp_min(1)
    context = (context * good.sum(1)).sum()
    loss = 0.5 * (hard + hint) + 0.1 * (visual + context)
    return loss, torch.stack([hard.detach(), hint.detach(), visual.detach(), context.detach()])


def sample(data, k, lane):
    x, y = data.archive.pack(data.plan, k, lane)
    seed = sched.SEED + 2 * (k + 1) + lane
    batch = learn.observe(x, y, data.views, seed, training=True)
    events = y[:, :, 0].reshape(-1)
    pos = np.flatnonzero(events == learn.pen.DRAW)
    labels = data.labels[y[:, :, 1].reshape(-1)[pos]]
    assert np.all(labels >= 0)
    index = torch.from_numpy(pos).to(data.device, non_blocking=True)
    truth = torch.from_numpy(labels.astype(np.int64)).to(data.device, non_blocking=True)
    return batch, index, truth, int(np.count_nonzero(events != learn.pen.IGNORE))


class Trainer:
    def __init__(self, data, cert, arm):
        if arm not in ARMS:
            raise ValueError("Unknown compact writer")
        self.arm, self.data = arm, data
        self.net, self.teacher = initialized(cert, data.device, arm == "guided")
        self.initial = src.state(self.net)
        if self.teacher is not None:
            self.tutor = PartitionTutor(self.net.paint, self.teacher.paint)
        self.opt = learn.optimizer(self.net, torch.device(data.device).type == "cuda")

    def update(self, k):
        data = self.data
        n = int(data.plan.batch[k]["active"])
        assert n > 0
        rate = rates(k + 1)
        for group in self.opt.param_groups:
            group["lr"] = rate[group["kind"]]
        self.opt.zero_grad(set_to_none=True)
        count = draw = 0
        stats = 0
        for lane in (0, 1):
            b, index, truth, valid = sample(data, k, lane)
            count += valid
            draw += len(truth)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=torch.device(data.device).type == "cuda"
            ):
                if self.teacher is None:
                    loss = old.categorical(self.net, b, index, truth)
                    record = F.pad(loss.detach().view(1), (0, 3))
                else:
                    # Separate from image augmentation. A resumed step uses the same lane.
                    rng = torch.Generator(device=data.device).manual_seed(SEED + 10000000 + 2 * k + lane)
                    loss, record = guided_loss(self.net, self.teacher, self.tutor, b, index, truth, rng)
            (loss * (1.0 / n)).backward()
            stats = stats + record.double()
            del loss, b
        assert count == n
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, foreach=True)
        report = torch.cat((stats, norm.view(1).double()))
        torch._assert_async(torch.isfinite(report).all(), "Nonfinite objective or gradient")
        self.opt.step()
        return report, n, draw
