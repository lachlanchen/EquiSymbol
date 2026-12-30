"""Common schedule and full-page memory for the two visual writing conditions."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
import random

import numpy as np
import torch

from equisymbol import turn_reader, continuing_ink as m
from research.reading_windows import learning as original
from research.turn_memory import course
from . import materials, study as s
from .study import c, tm

PROGRAM = (("coqa", 2, 4e-4), ("tales", 12, 1.5e-4))
ROOT = turn_reader.DEFAULT.parent / "marked-evidence/root"


def dependencies():
    return [
        *materials.bindings(),
        s.path("materials"),
        s.R / "learning.py",
        s.R / "reference.py",
        s.R / "preflight.py",
        s.R / "train.py",
        "research/reading_windows/learning.py",
        "research/reading_transfer/batches.py",
        "tests/test_continuing_ink.py",
        "research/formal/WindowInk.lean",
        s.A / "kernel.json",
        *[
            "equisymbol/" + k + ".py"
            for k in (
                "continuing_ink",
                "turn_reader",
                "turn_attention",
                "phrase_reader",
                "window_reader",
                "window_system",
                "reading_on/filter",
                "reading_on/lanes",
                "reading_on/model",
            )
        ],
    ]


def reader(device="cuda:0"):
    release = c.read(s.A.parent / "marked-evidence/release.json", s.ROOT)
    model = turn_reader.Reader.load(
        root=ROOT, sha256=release["reader"], device=device, graphs=False
    )
    assert model.mode == "words"
    return model


def initial(doc, carry, device="cuda:0"):
    torch.manual_seed(s.SEED)
    net = m.Writer(doc["palette"]["letters"] + 1, carry)
    return net.to(device).train()


def optimizer(writer):
    return torch.optim.AdamW(
        writer.parameters(),
        lr=PROGRAM[0][2],
        betas=(0.9, 0.98),
        weight_decay=0.01,
        fused=True,
    )


@dataclass(frozen=True)
class Packet:
    batch: original.Batch
    row: np.ndarray
    width: int
    length: int
    letters: int

    def stamp(self):
        return (
            self.batch.stamp()
            + self.row.astype("<i4").tobytes()
            + np.array([self.width, self.length, self.letters], dtype="<i4").tobytes()
        )


def fingerprint(schedule):
    digest = sha256()
    for pack in schedule:
        digest.update(pack.stamp())
    return digest.hexdigest()


class Selection(original.Lesson):
    """Read the same visual windows as Root, ignoring its training answers."""

    def __init__(self, doc, phase, device="cuda:0"):
        feed = s.W / materials.DIRECTORY
        if phase == "coqa":
            root = course.BAG
            record = tm.read("course", s.TRAIN)

            def file(p):
                return c.check(p, record["files"][str(p)])
        else:
            assert phase == "tales"
            root = feed

            def file(p):
                return s.file(doc, str(p.relative_to(s.W)))

        path = root / "words"
        with np.load(file(path / "index.npz"), allow_pickle=False) as a:
            self.index = a["data"]
            self.pages = a["records"]
            self.labels = a["targets"]
        first = self.pages[:, 0]
        count = self.pages[:, 1]
        assert np.array_equal(first, np.cumsum(count) - count)
        assert int(count.sum()) == len(self.index)
        assert int(count.min()) >= 1 and int(count.max()) <= original.LIMIT
        self.maxcount = int(count.max())
        self.n = len(first)
        self.views = len(self.index)
        self.sizes = self.index[:, 1] + self.index[:, 2]
        self.addresses = self.index[:, 6]
        self.width = np.maximum.reduceat(self.sizes, first)
        self.groups = np.maximum.reduceat(self.addresses, first)
        # Each code word and each declared position belongs to exactly one row.
        assert self.pages.shape == (self.n, 5) and self.index.shape == (self.views, 7)
        assert (self.groups <= self.width + 6).all() and (
            self.width <= original.m.LIMIT
        ).all()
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
        self.run = original.transfer(
            file(path / "runs"), "<i2", (self.views, 966), device
        )
        self.codes = original.transfer(file(path / "marks"), "<i2", (-1, 3), device)
        assert self.codes.size(0) == int(self.sizes.sum())

        def tensor(x):
            return torch.from_numpy(x).to(device)

        self.bank = tensor(np.load(file(root / "bank.npy"), allow_pickle=False))
        self.lookup = tensor(np.load(file(root / "geometry.npy"), allow_pickle=False))
        self.idx = tensor(self.index.astype("i8"))
        self.target = tensor(self.labels.astype("i8"))
        self.lang = tensor(self.pages[:, 2].astype("i8"))
        self.shift = torch.arange(10, device=device)
        self.site = torch.arange(original.m.LIMIT, device=device)
        prior = (self.index[:, 4] - self.index[:, 3]) / self.pages[self.index[:, 5], 4]
        assert np.allclose(np.add.reduceat(prior, first), 1, rtol=1e-12)
        self.prior = tensor(np.log(prior).astype("f4"))
        previous = np.cumsum(self.index[:, 4] - self.index[:, 3]) - (
            self.index[:, 4] - self.index[:, 3]
        )
        self.base = tensor(
            (previous - previous[first][self.index[:, 5]] - self.index[:, 3]).astype(
                "i8"
            )
        )
        with np.load(
            s.file(doc, materials.DIRECTORY + "/" + phase + ".npz"), allow_pickle=False
        ) as source:
            self.order = source["ids"]
            self.lengths = source["lengths"]
            self.reindex = tensor(source["source"].astype("i8"))
            self.answer = tensor(source["targets"].astype("i8"))
        assert (
            np.all(np.diff(self.order) > 0)
            and 0 <= self.order.min()
            and self.order.max() < len(self.pages)
        )
        self.active = len(self.order)
        self.limits = self.pages[:, 3:5].sum(1) + 1
        self.out = torch.arange(s.MAXIMUM + 1, device=device)
        self.length = tensor(self.lengths.astype("i8"))
        assert (
            self.limits.max() <= 4353
            and 1 < self.lengths.min() <= self.lengths.max() <= s.MAXIMUM + 1
        )
        self.answer_count = int(self.lengths.sum())

    def pack(self, rows):
        at = np.asarray(rows, dtype="i4")
        step = self.batch(self.order[at])
        return Packet(
            step,
            at,
            int(self.limits[step.documents].max()),
            int(self.lengths[at].max()),
            int(self.lengths[at].sum()),
        )

    def plan(self, epoch):
        rng = random.Random(s.SEED + epoch)
        bins = defaultdict(list)
        for item, doc in enumerate(self.order):
            bucket = (
                (int(self.limits[doc]) - 1) // 384,
                (int(self.groups[doc]) - 1) // 160,
                (int(self.lengths[item]) - 1) // 40,
            )
            bins[bucket].append(item)
        result = []
        for group in bins.values():
            rng.shuffle(group)
            count = 0
            rows = []
            for item in group:
                size = int(self.pages[self.order[item], 1])
                if count + size > original.LIMIT:
                    result.append(self.pack(rows))
                    rows = []
                    count = 0
                rows.append(item)
                count += size
            if rows:
                result.append(self.pack(rows))
        rng.shuffle(result)
        assert np.array_equal(
            np.sort(np.concatenate([x.row for x in result])), np.arange(self.active)
        )
        assert sum(x.letters for x in result) == self.answer_count
        return result

    @torch.no_grad()
    def signals(self, root, packet):
        step = packet.batch
        inputs = self.read(step)[0]
        ndoc = len(step.documents)
        count = self.pages[step.documents, 1]
        doc = np.repeat(np.arange(ndoc), count)
        flat = np.concatenate((doc, step.windows, packet.row))
        owner, ix, row = torch.as_tensor(
            flat, device=self.device, dtype=torch.long
        ).split((len(doc), len(doc), ndoc))
        first = torch.nn.functional.pad(owner[1:] != owner[:-1], (1, 0), value=True)
        net = root.system.attention.scorer
        with m.observations(net) as views, torch.autocast("cuda", dtype=torch.bfloat16):
            net(*inputs)
        (v,) = views
        index = self.idx.index_select(0, ix)
        offset = self.base.index_select(0, ix)
        back = m.ownership(v, owner, first, offset, ndoc, packet.width)
        at = index[:, 0:1] + self.site[: step.width][None, :]
        raw = self.codes[:, 0].index_select(
            0, (at.flatten()).clamp_max(self.codes.size(0) - 1)
        )
        glyph = m.merge(self.reindex.index_select(0, raw.long()).view_as(at), back)
        x = m.merge(v.signal, back)
        y = self.answer.index_select(0, row)[:, : packet.length].contiguous()
        mask = (
            self.out[None, : packet.length] < self.length.index_select(0, row)[:, None]
        )
        return (glyph, x, y, mask), back


def ramp(j, steps, peak):
    wait = max(1, math.ceil(steps / 20))
    if j < wait:
        return peak * (j + 1) / wait
    return peak * (0.55 + 0.45 * math.cos(math.pi * (j + 1 - wait) / (steps - wait)))


def update(net, opt, values, rate, letters):
    opt.param_groups[0]["lr"] = rate
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        surprisal, forecast = net(*values)
        total = surprisal.sum()
        extra = forecast.sum()
        cost = (total + 0.1 * extra) / letters
    cost.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
    opt.step()
    return torch.stack((total.detach(), extra.detach(), norm))
