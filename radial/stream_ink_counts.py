"""A title reader with a small cross-fitted optical memory.

No string, Unicode address, question or page is stored in this memory.
The first projection sees physical ink with or without the four counters.
"""

from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.torch import load
from . import stream_spot as old
from .stream_illustrated_writer import HERE, file_hash

BASE = Path("stream-v1/illustrated/ink-counts")
PLAN = "f9e0e3ff726047461bf8f4311b549f65a9f7b870a38a648e82071c1137eeb26f"
ROW = np.dtype([("key", "V32"), ("inside", "<u4"), ("outside", "<u4")])


def marks(ink):
    """Lossless layout of the original sums of four uint8 measurements."""
    ink = np.asarray(ink)
    if ink.dtype != np.float32 or ink.ndim != 2 or ink.shape[1] != 256:
        raise ValueError("Need 16 x 16 ink means")
    cells = np.rint(ink * 1020).astype("<u2")
    if np.any(cells > 1020) or not np.array_equal(cells.astype(np.float32) / 1020, ink):
        raise ValueError("Nonphysical measurements")
    return [sha256(x).digest() for x in cells]


def signals(counts):
    if counts.dtype.kind not in "iu" or counts.shape[-1] != 2 or np.any(counts < 0):
        raise ValueError("Expect two exact nonnegative counts")
    u, v = np.moveaxis(counts.astype(np.float64), -1, 0)
    return np.stack(
        [np.log2(1 + u) / 16, np.log2(1 + v) / 16, (u - v) / (4 + u + v), u + v == 0], axis=-1
    ).astype(np.float32)


def store_counts(keys, counts):
    if len(set(keys)) != len(keys) or any(len(p) != 32 for p in keys) or counts.shape != (len(keys), 2):
        raise ValueError("Coalesce identical stamps first")
    if counts.dtype.kind not in "iu" or np.any(counts < 0) or np.any(counts >= 2**32):
        raise ValueError("Counters must fit uint32")
    raw = np.empty(len(keys), dtype=ROW)
    raw["key"] = keys
    raw["inside"], raw["outside"] = counts.T
    return raw[(counts > 0).any(-1)].tobytes()


class Ledger:
    def __init__(self, data: bytes):
        if not data or len(data) % ROW.itemsize:
            raise ValueError("Incomplete optical table")
        items = np.frombuffer(data, dtype=ROW)
        counts = np.stack([items["inside"], items["outside"]], axis=-1)
        self.values = {bytes(key): i for i, key in enumerate(items["key"])}
        if len(self.values) != len(items) or not np.all(counts.any(-1)):
            raise ValueError("Repeated key or empty entry")
        self.evidence = signals(np.vstack([counts, np.zeros((1, 2), np.uint32)]))

    def encode(self, ink):
        ids = [self.values.get(k, -1) for k in marks(ink)]
        return np.concatenate([ink, self.evidence[ids]], axis=1)


class Input(nn.Module):
    def __init__(self, plane):
        super().__init__()
        self.base = plane
        self.offset = nn.Linear(4, old.D, bias=False)
        nn.init.zeros_(self.offset.weight)
        self.enabled = True

    def forward(self, x):
        main = self.base(x[..., :256])
        if not self.enabled:
            return main
        return main + self.offset(x[..., 256:])


class Finder(old.Finder):
    def __init__(self, initial=None):
        super().__init__()
        if initial is not None:
            self.load_state_dict(initial, strict=True)
        self.plane = Input(self.plane)


class Measured(nn.Module):
    """Preserve the original field masks, tie rule, copying and confidence."""

    def __init__(self, actor, ledger):
        super().__init__()
        self.actor = actor
        self.ledger = ledger

    def forward(self, x, q, n):
        if len(x) != 1 or x.requires_grad:
            raise ValueError("Use one observed inquiry")
        data = self.ledger.encode(x[0].cpu().numpy())
        return self.actor(torch.from_numpy(data)[None].to(x.device), q, n)


def restore(pin, *, root=HERE, device="cpu", enabled=True):
    home = Path(root) / ".local" / BASE
    doc = Path(root) / "evidence" / BASE
    path = doc / "fit.json"
    if not pin or file_hash(path) != pin:
        raise ValueError("Unverified title reader")
    metadata = json.loads(path.read_bytes())
    versions = metadata["epochs"]
    picked = min(versions, key=lambda v: v["validation"]["nats"])
    if (
        metadata["plan"] != PLAN
        or [r["epoch"] for r in versions] != [1, 2, 3, 4]
        or metadata["selected"] != picked["epoch"]
    ):
        raise ValueError("Not the registered validation selection")
    weights = (home / f"epoch{picked['epoch']}.safetensors").read_bytes()
    raw = (home / "counts.bin").read_bytes()
    if sha256(weights).hexdigest() != picked["weight"] or sha256(raw).hexdigest() != metadata["counts"]:
        raise ValueError("Changed weight or optical memory")
    actor = Finder()
    actor.load_state_dict(load(weights), strict=True)
    if (
        sum(p.numel() for p in actor.parameters()) != metadata["parameters"]
        or metadata["parameters"] != 83138
    ):
        raise ValueError("Unexpected parameter count")
    actor.plane.enabled = bool(enabled)
    return old.Locator(Measured(actor.to(device), Ledger(raw)), "ink")
