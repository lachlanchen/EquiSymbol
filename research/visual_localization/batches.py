"""Paired page batching and exact marginal likelihood over acceptable word spans."""

from __future__ import annotations
from dataclasses import dataclass
import random

from safetensors.torch import load_file
import numpy as np
import torch

from equisymbol import ink_pointer as ink
from . import collect as c, population as p

SEED = 619308
TARGET = 4096
CAP = 32
PASSES = 10


@dataclass
class Index:
    sizes: torch.Tensor
    pages: torch.Tensor
    offsets: torch.Tensor
    layout: torch.Tensor
    positives: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor

    def to(self, device):
        return Index(*(x.to(device) for x in vars(self).values()))


@dataclass
class Targets:
    joint: torch.Tensor
    begin: torch.Tensor
    end: torch.Tensor


def index(group):
    sizes = []
    columns = []
    pages = []
    i = 0
    j = 0
    where = []
    geometry = []
    for r in group:
        n = len(r["boxes"])
        if not n:
            raise ValueError("No legal proposal")
        geometry.append(ink.geometry(r["boxes"], r["lines"], r["scores"], r["size"]))
        for q in r["queries"]:
            if not q["targets"]:
                raise ValueError("Unsupervised query in training plan")
            for a, b in q["targets"]:
                if not (0 <= a < b <= n and b - a <= ink.LENGTHS):
                    raise ValueError("Invalid training span")
                where.append((j + a, j + b - 1, b - a - 1))
            pages.append(i)
            columns.append(j)
            sizes.append(n)
            j += n
        i += n
    start, end, length = np.asarray(where, dtype=np.int64).T
    spans = torch.zeros((j, ink.LENGTHS), dtype=torch.bool)
    finishes = torch.zeros(j, dtype=torch.bool)
    spans[start, length] = True
    finishes[end] = True
    return Index(
        torch.tensor(sizes),
        torch.tensor(pages),
        torch.tensor(columns),
        torch.cat(geometry),
        spans,
        spans.any(-1),
        finishes,
    )


def schedule(group, rng):
    """Bucket by page length with random tie breaking. Every example appears once."""
    lengths = [len(x["boxes"]) for x in group for _ in x["queries"]]
    order = list(range(len(lengths)))
    rng.shuffle(order)
    order.sort(key=lambda j: lengths[j])
    packs = []
    batch = []
    for j in order:
        k = lengths[j]
        if k > TARGET or k <= 0:
            raise ValueError("No legal batch length")
        if batch and (len(batch) == CAP or (len(batch) + 1) * k > TARGET):
            packs.append((lengths[batch[-1]], batch))
            batch = []
        batch.append(j)
    if batch:
        packs.append((lengths[batch[-1]], batch))
    rng.shuffle(packs)
    assert sorted(j for _, ids in packs for j in ids) == list(range(len(lengths)))
    return packs


def course(groups):
    rng = random.Random(SEED)
    for epoch in range(PASSES):
        order = list(range(len(groups)))
        rng.shuffle(order)
        for block in order:
            yield epoch, block, schedule(groups[block], rng)


class Table:
    def __init__(self, idx, features):
        self.idx, self.features = idx, features

    @classmethod
    def load(cls, group, block, arm, device):
        idx = index(group).to(device)
        if arm == "geometry":
            return cls(idx, None)
        public, local = c.path(block)
        if p.sha(local) != p.read(public)["result"]["sha256"]:
            raise ValueError("Feature archive changed")
        features = load_file(local, device=str(device))
        if {k: tuple(x.shape) for k, x in features.items()} != c.tiles(group) or any(
            v.dtype != torch.uint8 for v in features.values()
        ):
            raise ValueError("Feature dimensions")
        return cls(idx, features)

    def batch(self, n, ids):
        idx = self.idx
        device = idx.sizes.device
        rows = torch.as_tensor(ids, device=device)
        col = torch.arange(n, device=device)
        valid = col[None, :] < idx.sizes[rows, None]
        repeat = valid * col[None, :]
        words = repeat + idx.pages[rows, None]
        pairs = repeat + idx.offsets[rows, None]
        request = ink.Request(idx.layout[words], valid)
        if self.features is not None:
            request.words = self.features["words"][words]
            request.fields = self.features["attention"][pairs].transpose(1, 2)
            request.question = self.features["summary"][rows]
        tgt = Targets(
            idx.positives[pairs] & valid[:, :, None],
            idx.starts[pairs] & valid,
            idx.ends[pairs] & valid,
        )
        return request, tgt


def loss(output, tgt):
    logits = output.spans.float()
    partition = logits.flatten(2).logsumexp(-1)

    def marginal(mask):
        rows = logits.masked_fill(~mask[:, None], -torch.inf)
        return (partition - rows.flatten(2).logsumexp(-1)).mean(1)

    exact = marginal(tgt.joint)
    beginnings = marginal(tgt.begin[:, :, None])
    endings = marginal(ink.right(tgt.end[:, :, None]).squeeze(-1))
    aux = torch.zeros_like(exact) if output.prediction is None else output.prediction
    total = exact + 0.15 * (beginnings + endings) + 0.08 * aux
    return total, exact, aux


def stats(scores, tgt):
    pick = scores.spans.detach().flatten(2).argmax(-1)
    return tgt.joint.flatten(1).gather(-1, pick)
