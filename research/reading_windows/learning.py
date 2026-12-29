"""Length-packed GPU course. The page, including all its views, stays together."""

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
from safetensors.torch import load_file

from equisymbol import window_reader as m
from equisymbol.geometry_system import reconstruct
from research.reading_transfer.batches import transfer

from . import build
from . import study as s
from .study import c

EPOCHS = 3
LIMIT = 32


def files():
    paths, d = build.dependency()
    return [
        s.R / "build.py",
        s.R / "reserve.py",
        s.R / "learning.py",
        s.path("course"),
        s.path("reserve"),
        c.check(s.A / "learning.md", build.RULE),
        "equisymbol/window_reader.py",
        "equisymbol/evidence_reader.py",
        "equisymbol/geometry_system.py",
        "equisymbol/phrase_reader.py",
        "equisymbol/phrase_runs.py",
        "equisymbol/phrase_system.py",
        "radial/stream_image_pointer.py",
        "research/reading_transfer/batches.py",
        paths["reader"],
        paths["phrases"],
        *d,
    ]


def init(device):
    torch.manual_seed(s.SEED)
    paths, _ = build.dependency()
    lex = c.read(paths["phrases"])
    base = reconstruct(len(lex["scores"]), load_file(str(paths["reader"])))
    assert len(base.layers) == 12
    r = m.Reader(base)
    return r.to(device).requires_grad_(True).train()


def signature(model):
    k = sha256()
    for name, t in sorted(model.state_dict().items()):
        k.update(name.encode())
        k.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return k.hexdigest()


@dataclass(frozen=True)
class Batch:
    documents: np.ndarray
    windows: np.ndarray
    width: int
    groups: int
    slots: int

    @property
    def estimates(self):
        return len(self.windows) * self.width, len(self.windows) * self.groups

    def stamp(self):
        return np.asarray(
            [
                len(self.documents),
                len(self.windows),
                self.width,
                self.groups,
                self.slots,
                *self.documents,
                *self.windows,
            ],
            dtype="<i4",
        ).tobytes()


def digest(plan):
    h = sha256()
    for x in plan:
        h.update(x.stamp())
    return h.hexdigest()


def multiple(n):
    return (int(n) + 7) // 8 * 8


class Lesson:
    def __init__(self, record, arm, device="cuda"):
        assert arm in build.ARMS
        root = s.W / build.BAG
        path = root / arm

        def file(p):
            return c.check(p, record["files"][str(p)])

        with np.load(file(path / "index.npz"), allow_pickle=False) as a:
            self.index = a["data"]
            self.pages = a["records"]
            self.labels = a["targets"]
        first = self.pages[:, 0]
        count = self.pages[:, 1]
        assert np.array_equal(first, np.cumsum(count) - count)
        assert int(count.sum()) == len(self.index)
        assert int(count.min()) >= 1 and int(count.max()) <= LIMIT
        self.maxcount = int(count.max())
        self.n = len(first)
        self.views = len(self.index)
        self.sizes = self.index[:, 1] + self.index[:, 2]
        self.addresses = self.index[:, 6]
        self.width = np.maximum.reduceat(self.sizes, first)
        self.groups = np.maximum.reduceat(self.addresses, first)
        # Each code word and each declared position belongs to exactly one row.
        assert self.pages.shape == (self.n, 5) and self.index.shape == (self.views, 7)
        assert (self.groups <= self.width + 6).all() and (self.width <= m.LIMIT).all()
        assert np.array_equal(self.index[:, 5], np.repeat(np.arange(self.n), count))
        assert np.array_equal(
            self.pages[:, 4],
            np.add.reduceat(self.index[:, 4] - self.index[:, 3], first),
        )
        slot = np.arange(self.maxcount)
        members = first[:, None] + slot
        members[slot[None, :] >= count[:, None]] = -1
        self.offset = members
        self.device = device
        self.run = transfer(file(path / "runs"), "<i2", (self.views, 966), device)
        self.codes = transfer(file(path / "marks"), "<i2", (-1, 3), device)
        assert self.codes.size(0) == int(self.sizes.sum())

        def tensor(x):
            return torch.from_numpy(x).to(device)

        self.bank = tensor(np.load(file(root / "bank.npy"), allow_pickle=False))
        self.lookup = tensor(np.load(file(root / "geometry.npy"), allow_pickle=False))
        self.idx = tensor(self.index.astype("i8"))
        self.target = tensor(self.labels.astype("i8"))
        self.lang = tensor(self.pages[:, 2].astype("i8"))
        self.shift = torch.arange(10, device=device)
        self.site = torch.arange(m.LIMIT, device=device)
        prior = (self.index[:, 4] - self.index[:, 3]) / self.pages[self.index[:, 5], 4]
        assert np.allclose(np.add.reduceat(prior, first), 1, rtol=1e-12)
        self.prior = tensor(np.log(prior).astype("f4"))

    def batch(self, ids):
        doc = np.array(ids, dtype="i4")
        sel = self.offset[doc]
        at = sel[sel >= 0]
        assert 0 < len(at) <= LIMIT
        return Batch(
            doc,
            at,
            multiple(self.width[doc].max()),
            min(966, multiple(self.groups[doc].max())),
            int(self.pages[doc, 1].max()),
        )

    def plan(self, epoch):
        rng = random.Random(s.SEED + epoch)
        packs = defaultdict(list)
        for i, (w, d) in enumerate(zip(self.width, self.groups, strict=True)):
            packs[(int(w - 1) // 128, int(d - 1) // 64)].append(i)
        steps = []
        for ids in packs.values():
            rng.shuffle(ids)
            at = []
            n = 0
            for i in ids:
                a = int(self.pages[i, 1])
                if n + a > LIMIT:
                    steps.append(self.batch(at))
                    at = []
                    n = 0
                at.append(i)
                n += a
            if at:
                steps.append(self.batch(at))
        rng.shuffle(steps)
        assert np.array_equal(
            np.sort(np.concatenate([x.documents for x in steps])), np.arange(self.n)
        )
        assert np.array_equal(
            np.sort(np.concatenate([x.windows for x in steps])), np.arange(self.views)
        )
        return steps

    def read(self, step):
        d, j = step.documents, step.windows
        n = self.pages[d, 1]
        members = np.arange(step.slots)[None, :] + np.cumsum(n)[:, None] - n[:, None]
        members[np.arange(step.slots)[None, :] >= n[:, None]] = -1
        packed = torch.as_tensor(
            np.concatenate([d, j, members.ravel()]),
            device=self.device,
            dtype=torch.long,
        )
        ids, views, lookup = torch.split(packed, [len(d), len(j), members.size])
        ix = self.idx.index_select(0, views)
        sizes = ix[:, 1:3]
        t = self.site[: step.width][None, :]
        pad = t >= sizes.sum(1, keepdim=True)
        at = (ix[:, :1] + t).masked_fill(pad, 0)
        raw = self.codes.index_select(0, at.flatten()).view(len(j), step.width, 3)
        glyph, mark, bits = raw.long().masked_fill(pad[:, :, None], 0).unbind(-1)
        isq = t < sizes[:, :1]
        length = torch.where(isq, sizes[:, :1], sizes[:, 1:])
        pos = torch.where(isq, t, t - sizes[:, :1])
        index = (length * (length - 1) // 2 + pos).masked_fill(pad, 0)
        row = self.lookup.index_select(0, index.flatten()).view(*index.shape, 7)
        layout = torch.cat(
            [
                isq[:, :, None].float(),
                row.float() * (1 / 255),
                ((bits[:, :, None] >> self.shift) & 1).float(),
            ],
            dim=-1,
        )
        layout.masked_fill_(pad[:, :, None], 0)
        optics = self.bank.index_select(0, glyph.flatten()).view(*glyph.shape, -1)
        field = m.Field(
            self.run[:, : step.groups].index_select(0, views).long(),
            mark,
            optics,
            layout,
            sizes,
        )
        return (field, ix[:, 3:5]), (
            self.prior.index_select(0, views),
            lookup.reshape(members.shape),
            self.target.index_select(0, views),
            self.lang.index_select(0, ids),
        )


def make_opt(net):
    groups = defaultdict(list)
    for name, v in net.named_parameters():
        head = name.startswith("decision.")
        decay = v.ndim >= 2 and not name.startswith(("base.book.", "base.sequence"))
        groups[head, decay].append(v)
    return torch.optim.AdamW(
        [
            dict(
                params=v,
                weight_decay=0.01 if decay else 0.0,
                peak=2e-4 if head else 2e-5,
            )
            for (head, decay), v in groups.items()
        ],
        fused=True,
        eps=1e-8,
        betas=(0.9, 0.999),
    )


def ramp(i, total):
    up = min(max(1, math.ceil(0.06 * total)), total - 1)
    if i < up:
        return (i + 1) / up
    return 0.55 + 0.45 * math.cos(math.pi * (i + 1 - up) / (total - up))


def update(net, opt, lesson, step, i, total, arm):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g["lr"] = ramp(i, total) * g["peak"]
    features, y = lesson.read(step)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        reading = net(*features)
    nll, ll = m.objective(reading, *y, joint=arm == "joint")
    loss = (nll + 0.05 * ll).sum() / 16
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return torch.stack([nll.detach().sum(), ll.detach().sum(), norm, loss.detach()])
