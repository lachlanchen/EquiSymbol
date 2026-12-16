"""Visit every page once per epoch. Build both losses from the same ordinary reads."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
import struct
import numpy as np
import torch

from radial.stream_image_pointer import Page
from radial.stream_attention_transfer import SIDE
from . import corpus

SEED = 412971
BLOCK = 64
LIMIT = 32


@dataclass(frozen=True)
class Batch:
    rows: tuple[int, ...]
    pairs: int
    width: int
    labels: int

    def record(self):
        return (
            struct.pack("<4I", len(self.rows), self.pairs, self.width, self.labels)
            + np.asarray(self.rows, "<u4").tobytes()
        )


def plan(rows, pairs, epoch):
    """Shuffle pairs and singletons per length. Fill any partial pair batches with singles."""
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(rows):
        raise ValueError("Malformed reading plan")
    indexes = np.zeros(len(rows), bool)
    group = defaultdict(list)
    lone = defaultdict(list)
    lengths = rows["q"].astype(np.int64) + rows["p"]
    if min(lengths) < 2 or max(lengths) > 960 or min(rows["count"]) < 1:
        raise ValueError("Request exceeds the one-page budget")
    for a, b in pairs.tolist():
        if min(a, b) < 0 or max(a, b) >= len(rows) or a == b or indexes[[a, b]].any():
            raise ValueError("Invalid or repeated request")
        if rows[a]["p"] != rows[b]["p"]:
            raise ValueError("These pages have different sizes")
        indexes[[a, b]] = True
        group[(max(lengths[a], lengths[b]) - 1) // BLOCK].append((a, b))
    for i in np.flatnonzero(~indexes).tolist():
        lone[(lengths[i] - 1) // BLOCK].append(i)
    rng = np.random.Generator(np.random.PCG64(SEED + epoch))
    batches = []
    for k in sorted(set(group) | set(lone)):
        duos, singles = group[k], lone[k]

        def shuffle(a):
            return [a[i] for i in rng.permutation(len(a))]

        duos = shuffle(duos)
        singles = shuffle(singles)
        cursor = extra = 0
        while cursor < len(duos) or extra < len(singles):
            g = duos[cursor : cursor + LIMIT // 2]
            rest = singles[extra : extra + LIMIT - 2 * len(g)]
            ids = [j for ab in g for j in ab] + rest
            cursor += len(g)
            extra += len(rest)
            assert len(ids) <= LIMIT and lengths[ids].max() <= (k + 1) * BLOCK
            batches.append(Batch(tuple(ids), len(g), int(k + 1) * BLOCK, int(rows["count"][ids].max())))
    assert sum(b.pairs for b in batches) == len(pairs)
    ids = np.asarray([i for b in batches for i in b.rows])
    assert np.array_equal(np.sort(ids), np.arange(len(rows)))
    return shuffle(batches)


def digest(batches):
    h = sha256()
    for r in batches:
        h.update(r.record())
    return h.hexdigest()


def rate(step, total):
    if not 1 <= step <= total or total < 2:
        raise ValueError("Invalid update count")
    warm = math.ceil(total * 0.05)
    if step <= warm:
        return 1e-4 * step / warm
    x = math.pi * (step - warm) / (total - warm)
    return 1e-4 * (0.55 + 0.45 * math.cos(x))


def transfer(path, dt, shape, device):
    """Avoid a second full host copy when moving a multi-gigabyte layout to the card."""
    data = np.memmap(path, dt, "c").reshape(shape)
    return torch.from_numpy(data).to(device)


class Course:
    def __init__(self, lay, device):
        d = corpus.ROOT
        self.rows = np.fromfile(d / "index", corpus.FORMAT)
        self.matches = np.load(d / "pairs.npy", allow_pickle=False)
        self.device = device
        self.ink = transfer(d / "keys", "<i2", (-1,), device)
        self.layout = transfer(lay, "u1", (len(self.ink), SIDE), device)
        self.sites = transfer(d / "sites", "<i4", (-1,), device)
        self.width = torch.arange(960, device=device)
        self.slots = torch.arange(int(self.rows["count"].max()), device=device)
        self.plans = tuple(plan(self.rows, self.matches, i) for i in range(2))
        self.length = len(self.plans[0])
        assert len(self.plans[1]) == self.length

    def __getitem__(self, i):
        e, b = divmod(i, self.length)
        batch = self.plans[e][b]
        r = self.rows[list(batch.rows)]
        record = torch.as_tensor(r.view("<u4").reshape(-1, 6).astype("i8"), device=self.device)
        _, at, q, p, first, count = record.unbind(1)
        j = self.width[: batch.width][None, :]
        live = j < (q + p)[:, None]
        locations = (j + at[:, None]).masked_fill(~live, 0)
        keys = (self.ink[locations].long() & 65535).masked_fill(~live, 0)
        layout = self.layout[locations].masked_fill(~live[..., None], 0)
        k = self.slots[: batch.labels][None, :]
        empty = k >= count[:, None]
        gold = self.sites[(k + first[:, None]).masked_fill(empty, 0)].long().masked_fill(empty, -1)
        return Page(keys, layout, None, record[:, 2:4].contiguous()), gold, batch.pairs
