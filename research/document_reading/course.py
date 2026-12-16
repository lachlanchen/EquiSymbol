"""All windows of one question remain together, with regular language rehearsal."""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
from statistics import median
import struct

import numpy as np
import torch

from equisymbol.scan_intervals import marginal, correction
from equisymbol.scan_reader import BATCH, Field
from research.reading_transfer import learning as broad, interaction
from . import supervision as s


@dataclass(frozen=True)
class Selection:
    views: tuple
    windows: int
    width: int


@dataclass(frozen=True)
class PageBatch:
    field: Field
    offsets: torch.Tensor
    owners: torch.Tensor
    cases: int
    sites: torch.Tensor
    weight: torch.Tensor


def schedule(queries, epoch):
    groups = defaultdict(list)
    for i, z in enumerate(queries):
        if not 0 < z[1] <= s.LIMIT or not 0 < z[2] <= 960 or z[2] % 32:
            raise ValueError("Bad window count")
        groups[int(z[2])].append(i)
    rng = np.random.Generator(np.random.PCG64(s.SEED + epoch))
    output = []
    for width in sorted(groups):
        seq = groups[width]
        rng.shuffle(seq)
        cols = 0
        local = []
        for ix in seq:
            num = int(queries[ix, 1])
            if local and cols + num > BATCH:
                output.append(Selection(tuple(local), cols, width))
                local.clear()
                cols = 0
            local.append(ix)
            cols += num
        if local:
            output.append(Selection(tuple(local), cols, width))
    rng.shuffle(output)
    if not output or sorted(k for batch in output for k in batch.views) != list(range(len(queries))):
        raise ArithmeticError("Some training questions are missing")
    return output


def tasks(course, epochs):
    seen = 0
    extra = 0
    for epoch in range(epochs):
        for batch in course.orders[epoch]:
            seen += 1
            yield epoch, batch
            if seen % 4 == 0:
                yield epoch, extra
                extra += 1


def digest(sequence):
    h = sha256()
    n = 0
    for epoch, batch in sequence:
        if isinstance(batch, int):
            h.update(struct.pack("<3I", epoch, 0, batch))
        else:
            h.update(struct.pack("<4I", epoch, len(batch.views), batch.windows, batch.width))
            h.update(np.asarray(batch.views, "<u4").tobytes())
        n += 1
    return n, h.hexdigest()


def budget(times, course):
    if len(times) < 128 or not all(math.isfinite(d) and d > 0 for d in times):
        raise ValueError("Not enough timing data")
    block = times[-128:]
    seconds = max(sum(block) / len(block), median(block)) * 1.15
    projected = {}
    for count in (6, 4, 3, 2, 1):
        steps, stamp = digest(tasks(course, count))
        projected[str(count)] = steps * seconds
        if steps * seconds <= 1350:
            return dict(traversals=count, order=stamp, steps=steps, projected=projected, seconds=seconds)
    return dict(traversals=0, order=None, steps=0, projected=projected, seconds=seconds)


class Course:
    def __init__(self, device):
        self.device = device
        self.windows = np.fromfile(s.DIR / "fields.i64", "<i8").reshape(-1, 8)
        self.queries = np.fromfile(s.DIR / "queries.i64", "<i8").reshape(-1, 6)

        def ink(name, dtype, shape):
            return torch.from_numpy(np.memmap(s.DIR / name, dtype=dtype, mode="c").reshape(shape)).to(
                device
            )

        self.keys = ink("ids.i32", "<i4", (-1,))
        self.sites = ink("locations.i32", "<i4", (-1,))
        self.marks = ink("marks.u8", "u1", (-1, 18))
        self.geo = ink("geo.i8", "i1", (-1, 5))
        self.bank = torch.from_numpy(np.load(s.DIR / "ink.npy", allow_pickle=False)).to(device)
        self.slots = torch.arange(int(self.windows[:, 6].max()), device=device)
        self.cols = torch.arange(960, device=device)
        self.orders = [schedule(self.queries, k) for k in range(6)]

    def batch(self, selection):
        queries = self.queries[list(selection.views)]
        all_fields = np.concatenate([self.windows[j : j + n] for j, n, *_ in queries])
        weight = torch.from_numpy(((queries[:, 3] / queries[:, 4]) ** 2).astype("f")).to(self.device)
        if len(all_fields) != selection.windows or len(all_fields) > s.LIMIT:
            raise ValueError("Incomplete field allocation")
        nn = np.repeat(np.arange(len(queries)), queries[:, 1])
        if not np.array_equal(all_fields[:, 7], np.asarray(selection.views)[nn]):
            raise ValueError("Fields do not belong to the intended query")
        all_fields[:, -1] = nn
        labels = int(all_fields[:, 6].max())
        if labels <= 0:
            raise ValueError("No complete reference occurrence in batch")
        rows = torch.from_numpy(all_fields).to(self.device)
        start, q, body, offset, count, begin, amount, owner = rows.unbind(1)
        j = self.cols[None, : selection.width]
        pad = j >= (q + body)[:, None]
        idx = (start[:, None] + j).masked_fill(pad, 0)
        ids = self.keys[idx].masked_fill(pad, 0)
        layout = self.marks[idx].masked_fill(pad[..., None], 0)
        coordinates = self.geo[idx].masked_fill(pad[..., None], 0)
        field = Field(ids, layout, coordinates, rows[:, 1:3].contiguous())
        k = self.slots[None, :labels]
        missing = k >= amount[:, None]
        sites = self.sites[(k + begin[:, None]).masked_fill(missing, 0)].masked_fill(missing, -1)
        adjust = correction(field.sizes, offset, count, selection.width)
        return PageBatch(field, adjust, owner.contiguous(), len(queries), sites, weight)


def setup(model):
    if model.arm not in ("spatial", "flat"):
        raise ValueError("The original is frozen")
    model.requires_grad_(False).eval()
    main = []
    for name, x in model.base.named_parameters():
        if broad.adaptable(name):
            x.requires_grad_(True)
            main.append(x)
    for module in (model.base.late, model.base.blocks, model.base.ends, model.before, model.after):
        module.train()
    maps = [model.before.weight.requires_grad_(), model.after.weight.requires_grad_()]
    opt = torch.optim.AdamW(
        [dict(params=main, lr=0.0001), dict(params=maps, lr=0.001)],
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=maps[0].is_cuda,
    )
    torch.manual_seed(s.SEED)
    return opt


def rate(index, total):
    if not 1 <= index <= total:
        raise ValueError("Unknown update")
    warm = math.ceil(0.05 * total)
    if index <= warm:
        return index / warm
    return 0.55 + 0.45 * math.cos(math.pi * (index - warm) / (total - warm))


def update(model, opt, task, current, prior, bank, index, total):
    scale = rate(index, total)
    for g, peak in zip(opt.param_groups, (0.0001, 0.001), strict=True):
        g["lr"] = peak * scale
    opt.zero_grad(set_to_none=True)
    context = torch.autocast(bank.device.type, dtype=torch.bfloat16, enabled=bank.is_cuda)
    if isinstance(task, int):
        page, gold, k = prior[task % (prior.length * 2)]
        with context:
            scores = model.base(page, bank)
        nll, extra, margin = interaction.losses(scores.float(), page.sizes, gold, k)
        loss = (nll.sum() + extra.sum()) / len(gold)
        n = len(gold)
        normalized = nll.mean()
    else:
        batch = current.batch(task)
        with context:
            scores = model(batch.field, current.bank)
        losses = marginal(
            scores.float(),
            batch.offsets,
            batch.owners,
            batch.cases,
            batch.sites,
            torch.zeros_like(batch.sites),
        )
        loss = (losses * batch.weight).mean()
        normalized = losses.mean()
        n = batch.cases
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
        [x for g in opt.param_groups for x in g["params"]], 1.0, foreach=True
    )
    opt.step()
    return torch.stack([loss.detach(), normalized.detach(), grad]), n
