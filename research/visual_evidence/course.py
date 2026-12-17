"""Identical questions and offsets for both losses. No learned placeholder."""

from __future__ import annotations

import numpy as np
import torch
from radial.stream_attention_transfer import SIDE
from research.reading_transfer import batches, corpus
from equisymbol import evidence
from . import project


PASSES = 2
CHINESE = 8
ARMS = ("positive", "evidence")


def select(rows, split):
    """Repeat Chinese publisher training cases without copying pictures or targets."""
    if split not in project.SPLITS or not len(rows):
        raise ValueError("Unknown learning split")
    n = CHINESE if split == "train" else 1
    if not set(np.unique(rows["group"])).issubset({0, 1}):
        raise ValueError("Invalid language")
    idx = np.arange(len(rows))
    ids = np.tile(idx[rows["group"] == 1], n - 1)
    res = np.concatenate((idx, ids))
    selected = rows[res]
    assert len(selected) == len(rows) + (n - 1) * int((rows["group"] == 1).sum())
    return selected


def orders(rows, split):
    k = PASSES if split == "train" else 1
    paired = np.empty((0, 2), dtype="<u4")
    result = tuple(batches.plan(rows, paired, epoch) for epoch in range(k))
    assert len({len(r) for r in result}) == 1
    return result


class Course(batches.Course):
    def __init__(self, split, device, folder=project.BASE):
        if split not in project.SPLITS:
            raise ValueError("Training sources only")
        d = folder / split
        r = np.fromfile(d / "index", corpus.FORMAT)
        self.rows = select(r, split)
        self.plans = orders(self.rows, split)
        self.length = len(self.plans[0])
        self.device = device
        self.ink = batches.transfer(d / "keys", "<i2", (-1,), device)
        self.layout = batches.transfer(d / "layout", "u1", (len(self.ink), SIDE), device)
        self.sites = batches.transfer(d / "sites", "<i4", (-1,), device)
        self.width = torch.arange(960, device=device)
        self.slots = torch.arange(int(self.rows["count"].max()), device=device)

    def signature(self):
        return dict(
            exposures=len(self.rows), steps=self.length, orders=[batches.digest(p) for p in self.plans]
        )


def update(net, opt, bank, datum, step, total, arm):
    if arm not in ARMS:
        raise ValueError("Unknown objective")
    page, gold, paired = datum
    assert paired == 0
    for group in opt.param_groups:
        group["lr"] = batches.rate(step, total)
    opt.zero_grad(set_to_none=True)
    absent = (gold < 0).all(1)
    with torch.autocast(bank.device.type, dtype=torch.bfloat16, enabled=bank.is_cuda):
        logits = net(page, bank)
    values = evidence.risks(logits.float(), page.sizes, gold, absent, empty=arm == "evidence")
    loss = values.mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1.0, foreach=True)
    with torch.no_grad():
        chosen = logits.argmax(1) - page.sizes[:, 0] * evidence.INTERVAL
        hit = (chosen[:, None] == gold).any(1)
        record = torch.stack(
            (
                values.new_tensor(len(gold)),
                absent.sum(),
                hit.sum(),
                values.sum(),
                values.masked_fill(~absent, 0).sum(),
                norm,
            )
        ).double()
        torch._assert_async(torch.isfinite(record).all(), "Non-finite update")
    opt.step()
    return record


def progress(accumulator, steps):
    n, missing, hit, loss, loss_empty, gradient = accumulator.tolist()
    assert int(n) == n and int(missing) == missing and int(hit) == hit
    assert 0 <= hit <= n - missing and missing <= n
    return dict(
        queries=int(n),
        absent=int(missing),
        right_without_threshold=int(hit),
        nll=loss / n,
        present_sum=loss - loss_empty,
        absent_sum=loss_empty,
        gradient=gradient / steps,
    )
