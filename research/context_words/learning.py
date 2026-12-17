"""One visual trunk for answering, restoring and learning a masked word in context."""

from __future__ import annotations
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_visual_encoder import GLYPH, MASK, pick
from radial.stream_visual_quotation import frame
from equisymbol.grouped_reading import FREED
from equisymbol.context_reader import PARAMETERS, STRIDE
from research.glyph_context import learning as practice
from research.reading_transfer import batches, interaction
from research.question_change import student, paths, teacher as previous
from . import teacher

MODES = ("direct", "next", "aligned")
VISITS = 4
SEED = 412971
ACTIVE = ("encoder.layers.", "encoder.finish.", "encoder.separate.", "encoder.out.")
LATE = ("early.", "late.", "blocks.", "ends.")
METRICS = (
    "questions",
    "pairs",
    "nll",
    "assignment",
    "conditional",
    "transfers",
    "located",
    "both",
    "ordered",
    "predicted_rows",
    "pieces",
    "covered",
    "cosine",
    "objective",
    "predictor_norm",
    "gradient",
)
BOOK = tuple("book_" + v for v in practice.METRICS)


def stage(name):
    if name.startswith(ACTIVE):
        return "body"
    if name.startswith(LATE) or name == "length":
        return "selection"
    return None


def conceal(page, bank, intervals):
    """Cut whole pieces, preserving page length. No learned or measured layout survives."""
    keys, _, _, sizes = page
    if intervals.shape[0] != keys.size(0) or intervals.size(-1) != 2:
        raise ValueError("One mask plan per page")
    b, t = keys.shape
    src, role, live, _, _ = frame(sizes, t, STRIDE)
    starts, ends = intervals.long().unbind(-1)
    valid = starts >= 0
    torch._assert_async(
        (((starts == -1) & (ends == -1)) | (valid & (ends > starts) & (ends <= sizes[:, 1:2]))).all(),
        "Mask outside the passage",
    )
    offset = sizes[:, :1].long() + 2
    a = (starts + offset).masked_fill(~valid, 0)
    z = (ends + offset).masked_fill(~valid, 0)
    # Sum exact integer opening and closing events. A mask covers [a,z).
    edge = torch.zeros_like(role)
    edge.scatter_add_(1, a, valid.long())
    edge.scatter_add_(1, z, -valid.long())
    depth = edge.cumsum(1)
    torch._assert_async(((depth >= 0) & (depth <= 1)).all(), "Intersecting words")
    hidden = depth > 0
    torch._assert_async((~hidden | (role == GLYPH)).all(), "Invalid covered coordinate")
    role = role.masked_fill(hidden, MASK)
    # A covered value never indexes the optical table. Zero is the erasure row.
    visible = keys.gather(1, src).masked_fill(role != GLYPH, 0)
    visual = bank[visible.long()].float().masked_fill((visible == 0)[..., None], 0)
    return visual, role, live, a, valid


def match(predicted, reference, keep, *, rotate):
    """Compare directions only at the held sites of a given training request."""
    if predicted.shape != reference.shape or predicted.shape[:2] != keep.shape:
        raise ValueError("Inconsistent target shape")
    count = keep.sum(1)
    index = torch.arange(keep.size(1), device=keep.device)[None]
    torch._assert_async((keep == (index < count[:, None])).all(), "Piece order")
    active = count > 0
    torch._assert_async(((count > 1) | ~active).all(), "Need a real control target")
    if rotate:
        shifted = (index + 1).remainder(count[:, None].clamp_min(1))
        reference = pick(reference, shifted)
    cos = F.cosine_similarity(predicted.float(), reference.float(), dim=-1)
    average = cos.masked_fill(~keep, 0).sum(1) / count.clamp_min(1)
    return (1 - average).masked_fill(~active, 0), average, active


class Training(nn.Module):
    """Only net is kept after fitting. It has a single copy of each shared layer."""

    def __init__(self, shared, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.net = deepcopy(shared).requires_grad_(False).eval()
        del self.net.blocks[1]
        if self.net.size() != PARAMETERS - FREED:
            raise ArithmeticError("Model budget")
        self.predictor = None
        if mode != "direct":
            rng = torch.Generator(device="cpu").manual_seed(SEED + 1)
            weight = torch.empty(teacher.WIDTH, 256).uniform_(-1 / 16, 1 / 16, generator=rng)
            self.predictor = nn.Parameter(weight.to(self.net.length))
        for layer in [
            self.net.encoder.layers,
            self.net.encoder.finish,
            self.net.encoder.separate,
            self.net.encoder.out,
            self.net.early,
            self.net.late,
            self.net.blocks,
            self.net.ends,
        ]:
            layer.train().requires_grad_(True)
        self.net.length.requires_grad_(True)
        assert all(p.requires_grad == bool(stage(k)) for k, p in self.net.named_parameters())

    def optimizer(self):
        groups = []
        for name, factor in [("body", 0.5), ("selection", 1.0)]:
            params = [p for k, p in self.net.named_parameters() if stage(k) == name]
            groups.append(dict(name=name, params=params, factor=factor))
        if self.predictor is not None:
            groups.append(dict(name="auxiliary", params=[self.predictor], factor=5.0))
        torch.manual_seed(SEED)
        return torch.optim.AdamW(
            groups, lr=0.0001, betas=(0.9, 0.95), weight_decay=0.01, fused=self.net.length.is_cuda
        )

    def target(self, page, bank, intervals, target):
        x, roles, keep, sites, valid = conceal(page, bank, intervals)
        h = self.net.encoder(x, roles, attend=keep)
        prediction = F.linear(pick(h, sites), self.predictor)
        return match(prediction, target, valid, rotate=self.mode == "next")


class Feedback:
    """Retrieve just one quarter of the teacher's targets for a traversal."""

    def __init__(self, course, pin, mode):
        meta, payload = teacher.load(pin)
        book, data = previous.load(meta["bindings"]["signals"])
        assert meta["bindings"]["alignment"] == book["align"]
        self.summary = meta["counts"]
        self.device = course.device
        self.plans = course.plans
        self.width = course.length
        self.route, self.mass = (torch.from_numpy(np.array(x)).to(self.device) for x in data[:2])
        self.interval = self.value = None
        if mode != "direct":
            self.interval, self.value = (torch.from_numpy(x).to(self.device) for x in payload)
        self.bytes = sum(
            v.numel() * v.element_size()
            for v in (self.route, self.mass, self.interval, self.value)
            if v is not None
        )

    def __getitem__(self, i):
        cycle, k = divmod(i, self.width)
        ids = torch.as_tensor(self.plans[cycle][k].rows, device=self.device)
        interval = value = None
        if self.interval is not None:
            interval = self.interval[ids, cycle::VISITS]
            value = self.value[ids, cycle::VISITS]
        return self.route[ids], self.mass[ids], interval, value


def update(run, optimizer, bank, batch, signals, step, total, rehearse, mentor):
    if not 1 <= step <= total:
        raise ValueError("Update cursor")
    for group in optimizer.param_groups:
        group["lr"] = batches.rate(step, total) * group["factor"]
    optimizer.zero_grad(set_to_none=True)
    page, gold, k = batch
    n = len(gold)
    route, weights, interval, vectors = signals

    def mixed():
        return torch.autocast(bank.device.type, dtype=torch.bfloat16, enabled=bank.is_cuda)

    with mixed():
        scores = run.net(page, bank).float()
    nll, extra, margin = interaction.losses(scores, page.sizes, gold, k)
    aux, used = student.compete(scores, page.sizes, gold, route, weights, condition=True)
    risk = (nll.sum() + extra.sum() + aux.sum()) / n
    risk.backward()
    with torch.no_grad():
        locations = scores.argmax(1) - page.sizes[:, :1].flatten() * paths.SPAN
        good = (locations[:, None] == gold).any(1)
        both = good[: 2 * k].view(k, 2).all(1)
        zero = risk.new_zeros(())
        amount = agree = pieces = marks = slope = zero
        objective = risk.detach()
    if run.predictor is not None:
        with mixed():
            miss, cosine, active = run.target(page, bank, interval, vectors)
        predict = 2 * miss.mean()
        predict.backward()
        with torch.no_grad():
            amount, agree = active.sum(), cosine.sum()
            pieces = (interval[:, :, 0] >= 0).sum()
            marks = (interval[:, :, 1] - interval[:, :, 0]).sum()
            slope = run.predictor.grad.norm()
            objective = objective + predict.detach()
    book = torch.zeros(len(BOOK), dtype=torch.float64, device=bank.device)
    if rehearse is not None:
        with mixed():
            task = rehearse(0)
            loss, stats = practice.stamps(run.net, task, mentor)
        (practice.ALPHA * loss).backward()
        book = stats.detach()
        objective = objective + practice.ALPHA * loss.detach()
    params = [p for group in optimizer.param_groups for p in group["params"]]
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
    with torch.no_grad():
        stats = torch.stack(
            [
                zero + n,
                zero + k,
                nll.sum(),
                extra.sum(),
                aux.sum(),
                used.sum(),
                good.sum(),
                both.sum(),
                (margin > 0).sum(),
                amount,
                pieces,
                marks,
                agree,
                objective,
                slope,
                norm,
            ]
        ).double()
        report = torch.cat((stats, book))
        torch._assert_async(torch.isfinite(report).all(), "Invalid loss or gradient")
    optimizer.step()
    return report


def book_reader(shared):
    # The drawing routine expects this view of a frozen model.
    return SimpleNamespace(
        context=shared.encoder,
        names=shared.names,
        canvas=shared.canvas,
        training=shared.training,
        parameters=shared.parameters,
    )


def summarize(total, steps):
    v = dict(zip(METRICS + BOOK, total.tolist(), strict=True))
    for name in (
        "questions",
        "pairs",
        "transfers",
        "located",
        "both",
        "ordered",
        "predicted_rows",
        "pieces",
        "covered",
        "book_hidden",
        "book_visible",
        "book_hidden_exact",
        "book_visible_exact",
        "book_valid",
        "book_clean_exact",
    ):
        assert int(v[name]) == v[name]
        v[name] = int(v[name])
    for key in ("objective", "gradient", "predictor_norm"):
        v[key] /= steps
    for key in ("nll", "conditional"):
        v[key] /= v["questions"]
    v["assignment"] /= max(1, v["pairs"])
    v["cosine"] /= max(1, v["predicted_rows"])
    return v
