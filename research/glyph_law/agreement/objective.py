"""Two visual questions per fact with an identical causal pen and replay lane."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import ceil, cos, pi

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from equisymbol.edges import Parallel, Shapes
from radial import glyph_law
from radial import stream_visible_reply as pen
from radial import stream_written_page as native
from radial.stream_folio import Folio
from research.glyph_law import engine as e, inputs as src
from research.glyph_law.agreement import material as m, sampler as s
from research.stream_legend import read, sha

PARENT_FIT = "ed3c2ff3d74d79f7c1ca8f5e99b514ad7b0921dd761453efe66e6eb9b808369f"
PROBE = m.PUBLIC / "trial.json"
CODE = (
    "equisymbol/edges.py",
    "equisymbol/lessons.py",
    "research/glyph_law/agreement/objective.py",
    "research/glyph_law/agreement/fit.py",
    "research/glyph_law/agreement/trial.py",
    "radial/stream_written_page.py",
    "radial/stream_page_fill.py",
    "radial/stream_typebank.py",
    "radial/stream_unlabelled_reader.py",
    "research/glyph_law/fit.py",
)
LOG = 128


def pins():
    return e.pins() | m.bindings() | {n: sha(n) for n in CODE}


def read_model(device):
    prior = src.PUBLIC / "shared/fit.json"
    path = src.LOCAL / "shared/writer.safetensors"
    if sha(prior) != PARENT_FIT or sha(path) != m.PARENT:
        raise ValueError("Wrong visual starting point")
    student = pen.Writer(canvas=glyph_law.Shared(src.pictures()))
    student.load_state_dict(load_file(str(path)), strict=True)
    assert src.state(student) == read(prior)["variant"]
    torch.manual_seed(s.SEEDS[2])
    edge = Parallel(student.cfg.width, s.LIMIT, 10)
    return nn.ModuleDict(dict(student=student, edge=edge)).requires_grad_(True).train().to(device)


def rates(step):
    if not 1 <= step <= s.STEPS:
        raise ValueError("Update outside committed practice")
    warm = ceil(0.03 * s.STEPS)
    scale = step / warm if step <= warm else 0.54 + 0.46 * cos(pi * (step - warm) / (s.STEPS - warm))
    return dict(
        page=0.000025 * scale, decoder=0.00008 * scale, paint=0.00004 * scale, edge=0.001 * scale
    )


def move(x, device):
    return torch.from_numpy(x.astype(np.int64, copy=False)).to(device, non_blocking=True)


@dataclass
class Block:
    pixels: torch.Tensor
    roles: torch.Tensor
    history: pen.Canvas
    events: torch.Tensor
    at: torch.Tensor
    truth: torch.Tensor
    labels: torch.Tensor
    count: int
    marks: int


def block(q, y, views, targets, ink):
    """Use only index operations on the press. The writer gets no indices."""
    b, w = y.shape
    assert q.shape[0] == b and w == s.LIMIT
    device = views.device
    na = (y != 0).sum(-1)
    nq = (q != 0).sum(-1)
    n = ((int(nq.max()) + 7) // 4) * 4
    a = np.arange(b)
    fields = np.zeros((b, n), dtype=np.int64)
    fields[:, 2 : n - 2] = q[:, : n - 4]
    roles = np.where(fields, pen.CELL, pen.SOURCE_PAD)
    roles[:, 0] = native.START
    roles[:, 1] = native.USER
    roles[a, nq + 2] = native.END
    roles[a, nq + 3] = native.ASSISTANT
    pixels = views[move(fields, device)]
    roles = move(roles, device)
    # A hidden row t sees the actual physical answer only at positions <t.
    t = int(na.max()) + 1
    classes = move(y, device)
    events = np.full((b, t), pen.IGNORE, dtype=np.int64)
    events[:, :-1] = np.where(y[:, : t - 1], pen.DRAW, pen.IGNORE)
    events[a, na] = pen.HALT
    at = np.flatnonzero(events.reshape(-1) == pen.DRAW)
    j = move(np.flatnonzero(y.ravel()), device)
    x = ink[classes[:, : t - 1]]
    draws = F.pad(x.unsqueeze(2).expand(-1, -1, 3, -1), (0, 0, 0, 0, 1, 0))
    kinds = torch.full((b, t), pen.INK, device=device, dtype=torch.long)
    kinds[:, 0] = pen.BEGIN
    widths = F.pad((classes[:, : t - 1] != 0).long(), (1, 0))
    history = pen.Canvas(draws, kinds, widths)
    truth = targets.index_select(0, classes.flatten().index_select(0, j))
    return Block(
        pixels,
        roles,
        history,
        move(events, device),
        move(at, device),
        truth,
        classes,
        b + len(at),
        len(at),
    )


class Practice:
    def __init__(self, pin, device):
        self.data = m.check(pin)
        with np.load(m.TRAIN, allow_pickle=False) as a:
            # No terms, ground-truth roles or family identifiers are loaded.
            self.q, self.y, self.order, self.replay, alphabet, bank = (
                a[k] for k in ("queries", "answers", "permutation", "replay", "source", "bank")
            )
        _, active, letters = m.edgebank()
        assert np.array_equal(bank, active) and letters == self.data["bank"]
        assert self.order.shape == (s.STEPS, s.PACK) and self.replay.shape == (s.STEPS,)
        assert sha256(self.order.tobytes()).hexdigest() == self.data["permutation"]
        assert sha256(self.replay.tobytes()).hexdigest() == self.data["replay"]
        assert self.y.shape == (s.STEPS * s.PACK, s.LIMIT) and self.q.shape == (len(self.y), 2, m.LIMIT)
        assert 0 < self.q.max() <= len(alphabet) and self.y.max() == 10
        assert (self.q[:, :, 0] != 0).all() and (self.y[:, 0] != 0).all()
        for z in (self.q, self.y):
            assert not np.any((z[..., :-1] == 0) & (z[..., 1:] != 0))
        # Restore one physical copy of each visible tile. Cache parser-free
        # optical values, never an answer embedding. Zero is all padding.
        press = m.Sources()
        self.tiles = tuple(press.typed(chr(v)) for v in alphabet)
        self.eye = native.visual.camera(device="cpu")
        sheet = native.Page.query(Folio(self.tiles))
        measured = native.observe(self.eye, [sheet], "cpu").pixels[0, 2 : len(self.tiles) + 2].clone()
        self.views = F.pad(measured, (0, 0, 1, 0)).to(device)
        self.targets = move(np.r_[0, bank], device)
        rasters = src.pictures().numpy()[bank]
        self.shapes = Shapes(tuple(r.tobytes() for r in rasters))
        self.ink = F.pad(torch.from_numpy(rasters).float() / 255, (0, 0, 1, 0)).to(device)
        self.device = device

    def batch(self, k):
        ids = self.order[k]
        return block(
            self.q[ids].reshape(-1, m.LIMIT),
            self.y[ids].repeat(2, axis=0),
            self.views,
            self.targets,
            self.ink,
        )

    def fixed(self, k, count):
        from equisymbol.lessons import Lesson
        from equisymbol.continuation import History

        for i in self.order[k, :count]:
            line = tuple(native.square(self.shapes.tiles[x - 1]) for x in self.y[i] if x)
            target = History(Folio(line), ("stamp",) * len(line))
            for q in self.q[i]:
                page = native.Page.query(Folio(tuple(self.tiles[x - 1] for x in q if x)))
                yield Lesson(page, target)


def practice_loss(net, b, arm):
    student = net.student
    memory = student.encode(b.pixels, b.roles)
    states, _ = student.decode(memory, b.history)
    choice = student.verbs(memory, states)
    gate = F.cross_entropy(
        choice.flatten(0, 1), b.events.flatten(), ignore_index=pen.IGNORE, reduction="sum"
    )
    positions = states.flatten(0, 1).index_select(0, b.at)
    art = student.paint.study(student.stroke(positions), b.truth)
    slots = net.edge(states, b.labels, mode=arm)
    return gate, art, slots


def replay(data, net, k, lane):
    x, y = data.archive.pack(data.plan, k, lane)
    seed = e.sched.SEED + 2 * (k + 1) + lane
    b = e.learn.observe(x, y, data.views, seed, training=True)
    events = y[:, :, 0].reshape(-1)
    n = int(np.count_nonzero(events != pen.IGNORE))
    pos = np.flatnonzero(events == pen.DRAW)
    labels = data.labels[y[:, :, 1].reshape(-1)[pos]]
    assert n > 0 and np.all(labels >= 0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = e.categorical(net, b, move(pos, data.device), move(labels, data.device))
    return loss, n, len(pos)


class Trainer:
    def __init__(self, data, pages, arm):
        if arm not in m.ARMS or m.ARMS != Parallel.modes:
            raise ValueError("Choose one registered objective")
        self.arm, self.data, self.pages = arm, data, pages
        self.net = read_model(data.device)
        self.opt = e.learn.optimizer(self.net.student, True)
        self.opt.add_param_group(
            dict(params=list(self.net.edge.parameters()), kind="edge", weight_decay=0.0)
        )

    def update(self, k):
        for group in self.opt.param_groups:
            group["lr"] = rates(k + 1)[group["kind"]]
        self.opt.zero_grad(set_to_none=True)
        paper = self.pages.batch(k)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            decision, art, extra = practice_loss(self.net, paper, self.arm)
        ((decision + art) * (1.0 / paper.count) + 0.25 * extra).backward()
        n, draw = paper.count, paper.marks
        del paper
        value, prior, old_draw = replay(self.data, self.net.student, int(self.pages.replay[k]), k % 2)
        (value * (0.5 / prior)).backward()
        norms = [
            torch.nn.utils.clip_grad_norm_(p.parameters(), 1.0, foreach=True)
            for p in (self.net.student, self.net.edge)
        ]
        stats = torch.stack(
            [decision.detach(), art.detach(), extra.detach(), value.detach(), *norms]
        ).double()
        torch._assert_async(torch.isfinite(stats).all(), "Nonfinite loss or gradient")
        self.opt.step()
        return stats, n, draw, prior, old_draw
