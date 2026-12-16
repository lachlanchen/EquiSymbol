"""A shared optical trunk learns to reconstruct and to select original ink."""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from equisymbol.context_reader import ContextReader, TEACHER_LAYERS, ARMS, PARAMETERS, optical
from radial.stream_unlabelled_reader import camera
from radial.stream_visual_encoder import pick
from radial.stream_scalar import RADIX
from research import stream_glance_lesson as prior
from research import stream_visual_pretraining as restoration
from research import train_stream_parallel as paired
from research.answer_prediction.learning import mask
from research.pooled_reader import learning as older
from . import correlation as targets, addresses as ad

SEED = 602901
RATE = dict(pretrain=0.00025, field=0.0001, new=0.0005)
TAP = 2.0
PRACTICE = 32
EVERY = 8
MICRO = 64
ALPHA = 0.45
DRAW = "pretrain"
PRESET = (DRAW, *ARMS)
COUNT = PARAMETERS
METRICS = (*older.METRICS, "distance")
READ = (
    "supervised",
    "examples",
    "exact",
    "nll",
    "hellinger",
    "pairs",
    "same",
    "both",
    "loss_sum",
    "target_square",
    "predicted_square",
    "inner",
    "repeated",
    "hidden_repeated",
    "cells",
    "masked",
    "total",
)


def printings(device):
    """Recover the full fixed eye for the aligned Chinese page bank."""
    data = ad.index.pairs
    corpus = data.closed(ad.index.older.MATERIAL)
    original = data.restore(corpus, "training")
    result = optical(camera(device=device), original)
    assert torch.isfinite(result).all() and result.shape == (len(original), 384)
    return torch.cat((result.new_zeros(1, 384), result), dim=0).half().to(device)


class Targets:
    def __init__(self, rows, codes, group, rotation, device):
        self.codes = codes
        self.group = group
        self.rotation = rotation
        self.device = device
        self.tables = []
        for flag in (True, False):
            x = rows[(rows["group"] == 0) == flag]
            offsets = np.full((int(x["row"].max()) + 1, 3), -1, dtype="i8")
            offsets[x["row"]] = np.stack([x[k] for k in ("first", "question", "total")], 1)
            self.tables.append(offsets)
        self.positions = torch.arange(ad.MAX, device=device)[None, :]

    @classmethod
    def load(cls, pin, device):
        report = targets.authenticated(pin)
        record = ad.certified(targets.tower.FIRST)
        _, rows = ad.index.certify(ad.INDEX)
        _, _, groups, perm, _ = ad.inputs(record)
        n = record["positions"]
        assert report["positions"] == n == len(groups)
        codes = targets.transfer(targets.CACHE, (n, 2 * targets.N), device)
        return cls(
            rows,
            codes,
            torch.from_numpy(groups.astype("i2")).to(device),
            torch.from_numpy(perm.astype("i2")).to(device),
            device,
        )

    @torch.no_grad()
    def gather(self, tag, row_ids, page):
        offsets = self.tables[int(tag != "en")][row_ids]
        width = page.source.shape[1]
        if offsets.min() < 0 or offsets[:, 2].max() > width:
            raise ValueError("Unmapped training question")
        info = torch.as_tensor(offsets, device=self.device, dtype=torch.long)
        if tag != "en":
            info = info.repeat_interleave(2, 0)
        torch._assert_async(
            ((info[:, 1] == page.sizes[:, 0]) & (info[:, 2] == page.sizes.sum(-1))).all(),
            "Language and visible intervals differ",
        )
        col = self.positions[:, :width]
        use = col < info[:, 2:3]
        loc = (info[:, :1] + col).masked_fill(~use, 0)
        clusters = self.group[loc].long().masked_fill(~use, 0)
        shifted = self.rotation[loc].long().masked_fill(~use, 0)
        return self.codes[loc], clusters, shifted, use


def disagreement(y, sketches, arm, hidden):
    """Errors after projection onto the subspace of within-picture differences."""
    both, classes, rotation, live = sketches
    if arm not in ARMS:
        raise ValueError("Unknown teaching direction")
    folded = both[..., targets.N :] if arm == "text" else both[..., : targets.N]
    if arm == "shifted":
        folded = folded.gather(1, rotation[..., None].expand_as(folded))
    ref, repeated = targets.center(folded.float() / targets.SCALE, classes, live)
    delta, _ = targets.center(y.float(), classes, live)
    errors = (ref - delta).square().mean(-1)
    # A page with no marks in common contributes no additional gradient.
    count = repeated.sum()
    loss = errors.sum() / count.clamp_min(1)
    with torch.no_grad():
        report = torch.stack(
            [
                errors.sum(),
                ref.square().mean(-1).sum(),
                delta.square().mean(-1).sum(),
                (ref * delta).mean(-1).sum(),
                count,
                (hidden & repeated).sum(),
            ]
        ).double()
    return loss, report


class Learner(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in PRESET:
            raise ValueError("Unknown learner")
        self.model = ContextReader()
        self.arm = arm
        self.predictor = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, targets.N)
        )

    @torch.no_grad()
    def borrow(self, teacher):
        if (
            teacher.training
            or len(teacher.context.layers) != 12
            or any(p.requires_grad for p in teacher.parameters())
        ):
            raise ValueError("Require the registered frozen painter")
        original = self.model.encoder
        state = {k: v for k, v in teacher.context.state_dict().items() if not k.startswith("layers.")}
        for i, j in enumerate(TEACHER_LAYERS):
            state.update(
                {f"layers.{i}.{key}": x for key, x in teacher.context.layers[j].state_dict().items()}
            )
        original.load_state_dict(state, strict=True)
        self.model.canvas.load_state_dict(teacher.canvas.state_dict(), strict=True)
        self.model.names.load_state_dict(teacher.names.state_dict(), strict=True)

    def read(self, batch, sketches, step):
        page, bank, labels, together = batch
        partial, hidden = mask(page, step, SEED)
        state = self.model.states(partial, bank)
        scores = self.model.answer(state, page.sizes)
        base, stats = paired.objective(scores, labels, together, True)
        y = self.predictor(state)
        with torch.autocast(scores.device.type, enabled=False):
            cost, summary = disagreement(y, sketches, self.arm, hidden)
            loss = base + (0.0 if self.arm == "direct" else TAP) * cost
        with torch.no_grad():
            info = torch.stack([page.sizes.sum(), hidden.sum(), loss]).double()
        return loss, torch.cat([stats, summary, info])


def stamps(model, task, mentor=None):
    h = model.measurement(task.inputs, task.roles, task.sites)
    ink = model.canvas(h)
    scores = model.name(ink)
    raw, hits = restoration.digit_loss(scores, task.targets)
    with torch.no_grad():
        _, check = restoration.digit_loss(model.name(task.ink), task.targets)
    mse = (ink - task.ink).square().mean(-1)
    soft = torch.zeros_like(raw)
    distance = torch.zeros_like(raw)
    if mentor is not None:
        if mentor.training or any(p.requires_grad for p in mentor.parameters()):
            raise ValueError("Freeze teacher")
        with torch.no_grad():
            expected = pick(mentor.context(task.inputs, task.roles), task.sites)
            ref = mentor.names(mentor.canvas(expected))
        soft = sum(
            prior.divergence(a, b)
            for a, b in zip(scores.float().split(RADIX, -1), ref.float().split(RADIX, -1), strict=True)
        )
        distance = 1.0 - F.cosine_similarity(h.float(), expected.float(), dim=-1)
    cost = (raw + 24 * mse + 0.5 * soft + 2 * distance) * task.valid
    k = restoration.HIDDEN
    loss = cost[:, :k].sum() / task.valid[:, :k].sum().clamp_min(1) + 0.2 * cost[
        :, k:
    ].sum() / task.valid[:, k:].sum().clamp_min(1)
    with torch.no_grad():
        stats = [loss]
        for sl in (slice(None, k), slice(k, None)):
            valid = task.valid[:, sl]
            stats.extend([valid.sum(), *((v[:, sl] * valid).sum() for v in (hits, raw, mse))])
        stats.extend(
            (
                task.valid.sum(),
                (task.valid & check).sum(),
                (task.valid * soft).sum(),
                (task.valid * distance).sum(),
            )
        )
        return loss, torch.stack(stats).double()


def initialize(arm, device, state=None, teacher=None):
    torch.manual_seed(SEED)
    net = Learner(arm)
    if teacher is not None:
        if state is not None:
            raise ValueError("Supply one initialization")
        net.borrow(teacher)
    if state is not None:
        net.model.load_state_dict(state, strict=True)
    assert net.model.size() == COUNT
    net.train().to(device)
    groups = {}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if arm == DRAW:
            rate = RATE["pretrain"]
        elif not name.startswith(("model.encoder.", "model.canvas.")):
            rate = RATE["new"]
        else:
            rate = RATE["field"]
        key = (rate, 0.1 if p.ndim >= 2 else 0.0)
        groups.setdefault(key, []).append(p)
    options = [
        dict(params=parameters, peak=lr, lr=lr, weight_decay=decay)
        for (lr, decay), parameters in groups.items()
    ]
    torch.manual_seed(SEED + 1)
    return net, torch.optim.AdamW(options, betas=(0.9, 0.95), fused=torch.device(device).type == "cuda")


def update(net, opt, step, total, *, practice=None, mentor=None, read=None):
    if net.arm == DRAW and (mentor is None or read is not None):
        raise ValueError("Need visual pretraining alone")
    if net.arm != DRAW and (mentor is not None or read is None):
        raise ValueError("Only cached linguistic targets accompany visual QA")
    for g in opt.param_groups:
        g["lr"] = g["peak"] * prior.step_size(step, total)
    opt.zero_grad(set_to_none=True)
    d = next(net.parameters()).device.type
    stats = []
    if read is not None:
        with torch.autocast(d, dtype=torch.bfloat16, enabled=d == "cuda"):
            term, values = net.read(*read, step)
        term.backward()
        stats.append(values.detach())
    draw = 0
    if practice is not None:
        n = 2 if read is None else 1
        for j in range(n):
            task = practice(j)
            with torch.autocast(d, dtype=torch.bfloat16, enabled=d == "cuda"):
                loss, record = stamps(net.model, task, mentor)
            (loss / n * (1 if read is None else ALPHA)).backward()
            draw = draw + record
        draw[0] /= n
    else:
        draw = torch.zeros(len(METRICS), device=d, dtype=torch.float64)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
    all_stats = torch.cat((*stats, draw, norm.detach()[None].double()))
    torch._assert_async(torch.isfinite(all_stats).all(), "Non-finite training loss")
    opt.step()
    return all_stats
