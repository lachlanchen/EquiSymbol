"""A single schedule of packed visual examples for both credit rules."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

from equisymbol.glyph_composition import LITERALS, offsets
from .source import DATA

SEED = 617255
DRAWS = 129440
ENTRIES = 1516966
PASSES = 8
WIDTH = 20480
MAX_BATCH = 112


@dataclass(frozen=True)
class Pack:
    ids: np.ndarray
    n: int
    t: int
    k: int
    steps: int
    marks: int


def round_up(n, m):
    return int((n + m - 1) // m * m)


class Course:
    def __init__(self, folder=DATA):
        self.root = folder
        self.records = np.load(folder / "offsets.npy", allow_pickle=False)
        self.events = np.memmap(folder / "events.bin", dtype="<i4", mode="r").reshape(-1, 4)
        self.freq = np.maximum.reduceat(self.events[:, 3], self.records[:, 1])
        assert self.records.shape == (DRAWS, 6)
        assert self.records[:, 3].min() >= 2 and self.records[:, 4].min() >= 2
        assert self.records[:, 3].max() <= 4096 and self.records[:, 4].max() <= 64
        assert self.freq.max() <= 256

    def pack(self, ids):
        r = self.records[ids]
        return Pack(
            ids,
            round_up(r[:, 3].max(), 64),
            round_up(r[:, 4].max(), 4),
            max(8, round_up(self.freq[ids].max(), 8)),
            int(r[:, 4].sum()),
            int(r[:, 3].sum()),
        )

    def epoch(self, epoch):
        rng = np.random.Generator(np.random.PCG64(SEED + epoch))
        # Mix questions within source length bands. Separate longer trajectories
        # within a band to avoid padding a whole batch for a single long reply.
        n, t = self.records[:, 3:5].T
        batches = []
        order = rng.permutation(DRAWS)
        partition = np.lexsort((t[order] // 8, (n[order] - 1) // 64))
        order = order[partition]
        boundary = np.where(np.diff((n[order] - 1) // 64))[0] + 1
        for group in np.split(order, boundary):
            width = round_up(n[group[0]], 64)
            size = min(MAX_BATCH, WIDTH // width)
            count = (len(group) + size - 1) // size
            for rows in np.array_split(group, count):
                batches.append(self.pack(rows))
        rng.shuffle(batches)
        assert len(batches) > 1 and all(len(t.ids) * t.n <= WIDTH for t in batches)
        assert np.array_equal(np.sort(np.concatenate([b.ids for b in batches])), np.arange(DRAWS))
        return batches


def digest(packs):
    h = sha256()
    for p in packs:
        h.update(np.array([p.n, p.t, p.k, p.steps, p.marks, len(p.ids)], dtype="<i8").tobytes())
        h.update(p.ids.astype("<i8", copy=False).tobytes())
    return h.hexdigest()


@dataclass
class Feed:
    obs: torch.Tensor
    length: torch.Tensor
    history: torch.Tensor
    width: torch.Tensor
    valid: torch.Tensor
    live: torch.Tensor
    starts: torch.Tensor
    count: torch.Tensor
    literal: torch.Tensor


class Material:
    """Packed arrays live on the device. Visual ids never enter the network."""

    def __init__(self, course, device):
        self.device = torch.device(device)

        def move(x):
            return torch.from_numpy(np.array(x)).to(self.device)

        def saved(name):
            return np.load(course.root / (name + ".npy"), allow_pickle=False)

        def packed(name, dtype):
            return np.memmap(course.root / (name + ".bin"), dtype=dtype, mode="r")

        self.records = move(course.records)
        self.source = move(packed("source", "<i4"))
        self.events = move(course.events)
        self.occurrences = move(packed("starts", "<u2").astype(np.int32))
        self.observation = move(saved("observation"))
        ids = saved("palette")
        assert len(ids) == len(set(ids)) == LITERALS and 0 < ids.min() <= ids.max() < len(
            self.observation
        )
        vocab = np.full((len(self.observation),), -1, dtype=np.int64)
        vocab[ids] = np.arange(LITERALS)
        self.literal = move(vocab)
        self.source_i = torch.arange(4096, device=self.device)
        self.time_i = torch.arange(64, device=self.device)
        self.match_i = torch.arange(256, device=self.device)

    def __call__(self, p: Pack):
        no = torch.as_tensor(p.ids, device=self.device)
        base, ev, ix, length, steps, _ = self.records[no].unbind(-1)
        ci = self.source_i[: p.n]
        valid = ci[None] < length[:, None]
        glyph = self.source[base[:, None] + ci.clamp(max=length[:, None] - 1)].masked_fill(~valid, 0)
        obs = self.observation[glyph]
        ti = self.time_i[: p.t]
        live = ti[None] < steps[:, None]
        events = self.events[ev[:, None] + ti.clamp(max=steps[:, None] - 1)]
        width, first, single, hits = events.unbind(-1)
        # A stop gives width 0, no spelling, and no addresses. All padding
        # after the unique stop repeats it and is excluded from the loss.
        origin = (hits.cumsum(-1) - hits) + ix[:, None]
        mi = self.match_i[: p.k]
        addresses = origin[..., None] + mi
        starts = self.occurrences[addresses.masked_fill(mi >= hits[..., None], 0)]
        literal = self.literal[single]
        loc = first[:, :-1, None].clamp_min(0) + offsets(width[:, :-1])
        values = self.source[base[:, None, None] + loc]
        values = torch.where(width[:, :-1, None] <= 1, single[:, :-1, None], values)
        return Feed(obs, length, self.observation[values], width, valid, live, starts, hits, literal)
