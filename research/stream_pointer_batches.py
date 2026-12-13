"""Length buckets and a bounded GPU cache for frozen glyph measurements."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from math import cos, pi
import mmap

import numpy as np
import torch

from radial.stream_image_pointer import Page, INTERVAL, CELLS
from radial.stream_pointer_vision import AUX
from radial.stream_pointer_attention import WIDTHS
from research import pointer_structure as struct
from research import measure_stream_pointer as heads

SEED = 125395
BATCH = 32
EPOCHS = 5
BUCKET = 64
CACHE = 10 * 2**30


def plans(rows, seed=SEED):
    """Deterministic order common to all arms. Preserve the last short batch."""
    rng = np.random.Generator(np.random.PCG64(seed))
    buckets = defaultdict(list)
    for i, r in enumerate(rows):
        n = int(r["question"]) + int(r["page"])
        assert 2 <= n <= CELLS and int(r["task"]) in (0, 1)
        buckets[(n + BUCKET - 1) // BUCKET * BUCKET].extend([i] * (3 if r["task"] else 1))
    epochs = []
    for e in range(EPOCHS):
        steps = []
        for size, ids in sorted(buckets.items()):
            items = rng.permutation(ids)
            steps.extend((size, items[k : k + BATCH]) for k in range(0, len(items), BATCH))
        rng.shuffle(steps)
        assert np.array_equal(np.bincount(np.concatenate([v for _, v in steps])), 1 + 2 * rows["task"])
        epochs.append(steps)
    return epochs


def fingerprint(order):
    digest = sha256()
    for n, ids in order:
        digest.update(np.asarray([n, len(ids), *ids], dtype="<u4").tobytes())
    return digest.hexdigest()


def learning_rate(i, total):
    start = max(1, round(total * 0.05))
    assert 1 <= i <= total and start < total
    if i <= start:
        return 6e-4 * i / start
    return 6e-5 + 2.7e-4 * (1 + cos(pi * (i - start) / (total - start)))


def labels(rows, n, targets):
    truth = np.full((len(rows), int(max(rows["count"]))), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        start = int(r["start"])
        count = int(r["count"])
        actual = targets[start : start + count].astype(np.int64)
        q, p = int(r["question"]), int(r["page"])
        if not (0 < q and 0 < p and p + q <= n and count and len(actual) == count):
            raise ValueError("Missing question, page or target")
        if (
            np.any(actual < 0)
            or np.any(actual // INTERVAL + actual % INTERVAL >= p)
            or np.any(np.diff(actual) <= 0)
        ):
            raise ValueError("Target locations must be strictly increasing valid page intervals")
        truth[i, :count] = actual + q * INTERVAL
    return truth


def mirror(raw, device):
    """Bound temporary host space for read-only numpy memory maps."""
    result = torch.empty(raw.shape, dtype=torch.uint8, device=device)
    step = max(1, (32 * 2**20) // raw.shape[1])
    for i in range(0, len(raw), step):
        result[i : i + step].copy_(torch.from_numpy(np.array(raw[i : i + step])))
    return result


class Measurements:
    """Cache all structural features and a prefix of all attention measurements.

    The cache cut always falls between requests. Fetch a suffix batch directly
    from mapped pages. Padded entries use no observations from another query.
    """

    def __init__(self, rows, keys, targets, layout, attention, device, capacity=CACHE):
        self.device = device
        self.rows = rows
        self.targets = targets
        self.keys = torch.tensor(np.array(keys, dtype=np.int32), device=device)
        self.layout = mirror(layout, device)
        self.columns = torch.arange(CELLS, device=device)[None, :]
        n = rows["question"].astype(int) + rows["page"]
        assert np.array_equal(rows["keys"], np.cumsum(n) - n)
        assert np.array_equal(rows["start"], np.cumsum(rows["count"]) - rows["count"])
        assert sum(rows["count"].astype(int)) == len(targets)
        assert sum(n) == len(self.keys) == len(layout) and layout.shape[1] == AUX and keys.min() > 0
        assert self.keys.dtype == torch.int32 and len(rows)
        self.raw = attention
        self.cut = 0
        self.prefix = None
        if attention is not None:
            assert len(keys) == len(attention) and attention.shape[1] > 0
            nmax = capacity // attention.shape[1]
            self.cut = int(np.minimum(len(keys), nmax))
            if self.cut < len(keys):
                self.cut = int(rows["keys"][np.searchsorted(rows["keys"], self.cut, side="right") - 1])
            if self.cut:
                self.prefix = mirror(attention[: self.cut], device)
            if isinstance(attention, np.memmap):
                attention._mmap.madvise(mmap.MADV_DONTNEED)
                attention._mmap.madvise(mmap.MADV_RANDOM)

    @classmethod
    def load(cls, arm, device):
        data = struct.lens.data
        rows, keys = data.rows()
        layout = np.memmap(struct.FILE, "u1", "r").reshape(-1, AUX)
        gold = np.fromfile(data.DIR / "positions", "<u4")
        heads_raw = None
        if WIDTHS[arm]:
            heads_raw = np.memmap(heads.files(arm)[0], "u1", "r").reshape(-1, WIDTHS[arm])
        return cls(rows, keys, gold, layout, heads_raw, device)

    def batch(self, t, indices):
        rows = self.rows[indices]
        truth = labels(rows, t, self.targets)
        qpn = np.stack((rows["question"], rows["page"], rows["keys"]), axis=-1).astype(np.int64)
        sizes = torch.from_numpy(qpn).to(self.device, non_blocking=True)
        b = len(rows)
        here = self.columns[:, :t]
        valid = here < sizes[:, :2].sum(1, keepdim=True)
        address = (here + sizes[:, 2, None]).masked_fill(~valid, 0)
        keys = self.keys[address].masked_fill(~valid, 0)
        layout = self.layout[address].masked_fill(~valid[..., None], 0)
        attention = None
        if self.raw is not None:
            cold = np.flatnonzero(qpn[:, 2] >= self.cut)
            if self.prefix is not None:
                attention = self.prefix[address.masked_fill(address >= self.cut, 0)]
                attention.masked_fill_(~valid[..., None], 0)
            else:
                attention = torch.zeros((b, t, self.raw.shape[1]), dtype=torch.uint8, device=self.device)
            if len(cold):
                missing = np.zeros((len(cold), t, self.raw.shape[1]), dtype=np.uint8)
                for j, (q, p, i) in enumerate(qpn[cold]):
                    missing[j, : q + p] = self.raw[i : i + q + p]
                attention.index_copy_(
                    0,
                    torch.from_numpy(cold).to(self.device, non_blocking=True),
                    torch.from_numpy(missing).to(self.device, non_blocking=True),
                )
        return Page(keys, layout, attention, sizes[:, :2]), torch.from_numpy(truth).to(
            self.device, non_blocking=True
        )
