"""Two teachers. Only the pooled visual network survives deployment."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from equisymbol.pooled_reader import ARMS, GLOBAL, PooledReader, deposits
from radial.stream_scalar import RADIX
from research import stream_glance_lesson as prior
from research import stream_visual_pretraining as restoration
from research import train_stream_parallel as paired
from research.answer_prediction.learning import mask
from . import index, teacher


SEED = 602888
RATE = dict(pretrain=0.001, field=0.00035, new=0.0009)
TAP = 4.0
MICRO = 64
PRACTICE = 32
EVERY = 8
ALPHA = 0.45
DRAW = "pretrain"
PRESET = (DRAW, *ARMS)
COUNT = 382551
METRICS = (
    "loss",
    "hidden",
    "hidden_exact",
    "hidden_nll",
    "hidden_pixel",
    "visible",
    "visible_exact",
    "visible_nll",
    "visible_pixel",
    "valid",
    "clean_exact",
    "teacher_kl",
)
READ = (
    "supervised",
    "examples",
    "exact",
    "nll",
    "hellinger",
    "pairs",
    "same",
    "both",
    "addressed",
    "variation",
    "remaining",
    "cost",
    "weight",
    "eligible",
    "cells",
    "masked",
    "fraction_distributed",
    "active_sites",
    "distribution_entropy",
    "total",
)


class Sketches:
    """Supply the loss with external directions using the authenticated sample IDs."""

    def __init__(self, rows, sketches, endings, device):
        self.device = device
        self.vectors = sketches
        self.lookup = endings
        # The original English course indices interleave two languages.
        # Only the SQuAD rows participate. The two layouts of a Chinese
        # question both address its one original linguistic target.
        self.offsets = []
        for english in (True, False):
            f = rows[(rows["group"] == 0) == english]
            table = np.full((int(f["row"].max()) + 1, 3), -1, dtype="i8")
            table[f["row"]] = np.stack([f[k] for k in ("first", "question", "total")], 1)
            self.offsets.append(table)
        self.col = torch.arange(960, device=device)[None, :]

    @classmethod
    def load(cls, receipt, rows, device):
        codes = np.memmap(teacher.FILE, "i1", "r", shape=(receipt["tokens"], teacher.DIM))
        ends = np.fromfile(index.DIRECTORY / "endings", "<i4")
        assert ends.min() >= 0 and ends.max() == len(codes) - 1
        # Bound peak host memory independently of the complete cache.
        data = torch.empty(codes.shape, dtype=torch.int8, device=device)
        for i in range(0, len(codes), 131072):
            data[i : i + 131072].copy_(torch.from_numpy(codes[i : i + 131072].copy()))
        return cls(rows, data, torch.from_numpy(ends).to(device), device)

    @torch.no_grad()
    def gather(self, tag, ids, page):
        t = page.source.shape[1]
        is_pair = tag != "en"
        rows = self.offsets[int(is_pair)][ids]
        if rows.min() < 0 or rows[:, 2].max() > t:
            raise ValueError("Unmatched teaching row")
        a = torch.as_tensor(rows, dtype=torch.long, device=self.device)
        if is_pair:
            a = a.repeat_interleave(2, 0)
        torch._assert_async(
            ((a[:, 1] == page.sizes[:, 0]) & (a[:, 2] == page.sizes.sum(-1))).all(),
            "Visual and linguistic lengths differ",
        )
        sub = self.col[:, :t]
        take = (sub + a[:, :1]).masked_fill(sub >= a[:, 2:3], 0)
        pos = self.lookup[take]
        return self.vectors[pos].float()


def structural(sizes, width):
    t = torch.arange(width, device=sizes.device)[None]
    q = sizes[:, :1].long()
    total = sizes.sum(1, keepdim=True)
    part = torch.stack((t < q, (t >= q) & (t < total)), 1)
    return part, t


@torch.no_grad()
def target_codes(raw, sizes, displace):
    """Center on the marks in each field. Use equal total weight per nonempty field.

    Degenerate constant fields have no directional information. A centered zero
    has zero weight. Displacement then permutes both the values and their weight.
    """
    if raw.ndim != 3 or raw.size(2) != teacher.DIM:
        raise ValueError("Expected the two prescribed sketches")
    part, t = structural(sizes, raw.size(1))
    unit = part.float() / sizes.float().unsqueeze(-1)
    mean = unit @ raw.float()
    delta = raw.float() - torch.where(part[:, 0, :, None], mean[:, :1], mean[:, 1:])
    norm = delta.norm(dim=-1)
    good = (norm > 1e-3) & part.any(1)
    target = F.normalize(delta, dim=-1, eps=1e-3).masked_fill(~good[..., None], 0)
    contribution = (part & good[:, None]).float()
    contribution = (contribution / contribution.sum(-1, keepdim=True).clamp_min(1)).sum(1)
    if displace:
        field = sizes.long()
        base = field[:, :1]
        source = torch.where(
            part[:, 0], (t + base // 2) % base, base + (t - base + field[:, 1:] // 2) % field[:, 1:]
        )
        source = source.masked_fill(~part.any(1), 0)
        target = target.gather(1, source[..., None].expand_as(target))
        contribution = contribution.gather(1, source)
        contribution = contribution.masked_fill(~part.any(1), 0)
        target = target.masked_fill(~part.any(1).unsqueeze(-1), 0)
    return target, contribution


def forecast(predicted, targets, coefficients, plan):
    """Exact expected cosine cost with the same shares used by the page encoder.

    Per site the best unit vector points along its target sum. The two
    nonnegative terms separate variation forced by grouping from prediction
    error with that grouping held fixed.
    """
    unit = F.normalize(predicted.float(), dim=-1)
    aggregate = deposits(
        targets.float() * coefficients.float()[..., None], plan.weights.float(), plan.shift
    )
    total = coefficients.sum()
    agreement = (unit * aggregate).sum()
    cost = total - agreement
    with torch.no_grad():
        best = aggregate.norm(dim=-1).sum()
        stats = torch.stack(
            (agreement, total - best, best - agreement, cost, total, (coefficients > 0).sum())
        )
    return cost / total.clamp_min(1), stats.double()


class Learner(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in PRESET:
            raise ValueError(arm)
        self.arm = arm
        self.model = PooledReader(fixed=arm in (DRAW, "fixed"))
        self.predictor = (
            nn.Sequential(nn.Linear(GLOBAL, 2 * GLOBAL), nn.GELU(), nn.Linear(2 * GLOBAL, teacher.DIM))
            if arm != DRAW
            else None
        )

    def read(self, batch, sketches, step):
        page, bank, labels, together = batch
        partial, hidden = mask(page, step, SEED)
        scores, z, plan = self.model.fields(partial, bank)
        base, stats = paired.objective(scores, labels, together, True)
        y = self.predictor(z)
        with torch.autocast(scores.device.type, enabled=False):
            target, coef = target_codes(sketches, page.sizes, self.arm == "offset")
            term, measures = forecast(y, target, coef, plan)
            loss = base + (0.0 if self.arm == "blocked" else TAP) * term
        with torch.no_grad():
            h = plan.weights
            entropy = -(h * h.clamp_min(1e-12).log()).sum()
            moved = (h[..., 0] + h[..., 2]).sum()
            features = torch.stack(
                (page.sizes.sum(), hidden.sum(), moved, plan.live.sum(), entropy, loss)
            ).double()
        return loss, torch.cat((stats, measures, features))


def stamps(model, task, mentor=None):
    """Only a raster reaches the recognizer. The separate clean path trains the same eye."""
    ink, scores = model.restore(task.inputs[..., 128:], task.roles, task.sites)
    raw, hits = restoration.digit_loss(scores, task.targets)
    clean, check = restoration.digit_loss(model.name(task.ink), task.targets)
    mse = (ink - task.ink).square().mean(-1)
    soft = torch.zeros_like(raw)
    if mentor is not None:
        if mentor.training or any(p.requires_grad for p in mentor.parameters()):
            raise ValueError("Freeze visual teacher")
        with torch.no_grad():
            _, ref = mentor(task.inputs, task.roles, task.sites)
        soft = sum(
            prior.divergence(a, b)
            for a, b in zip(scores.float().split(RADIX, -1), ref.float().split(RADIX, -1), strict=True)
        )
    cost = (raw + 24 * mse + 0.25 * clean + 0.5 * soft) * task.valid
    k = restoration.HIDDEN
    loss = cost[:, :k].sum() / task.valid[:, :k].sum().clamp_min(1) + 0.2 * cost[
        :, k:
    ].sum() / task.valid[:, k:].sum().clamp_min(1)
    with torch.no_grad():
        stats = [loss]
        for sl in (slice(None, k), slice(k, None)):
            valid = task.valid[:, sl]
            stats.extend([valid.sum(), *((v[:, sl] * valid).sum() for v in (hits, raw, mse))])
        stats.extend((task.valid.sum(), (task.valid & check).sum(), (task.valid * soft).sum()))
        return loss, torch.stack(stats).double()


def initialize(arm, device, state=None):
    torch.manual_seed(SEED)
    net = Learner(arm)
    if state is not None:
        net.model.load_state_dict(state, strict=True)
    assert net.model.size() == COUNT
    net.train().to(device)
    groups = {}
    for name, p in net.named_parameters():
        if arm == DRAW:
            rate = RATE["pretrain"]
        elif name.startswith(
            ("predictor.", "model.layout.", "model.ends.", "model.length", "model.field.grouping.")
        ):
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
