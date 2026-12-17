"""Prepare uncontracted teacher fields and matching edited student fields."""

from __future__ import annotations

import numpy as np
import torch
from equisymbol.visual_roles import FLAG
from radial.stream_attention_transfer import positions
from research.question_change import paths as d
from research.visual_phrases import learning as base
from research.evidence_geometry import train as prior, learning
from research.reading_transfer.batches import transfer
from . import course as c


def geometry():
    """The eight position channels are a common function of length and offset."""
    data = np.zeros((961, 960, 8), np.uint8)
    x = np.ones(961, np.uint16)
    for length in range(1, 961):
        data[length, :length] = positions(x[: length + 1], 1)[1:, :8]
    return data


def structure(table, shift, side, sites, q, total, live):
    first = sites < q
    length = torch.where(first, q, total - q)
    addresses = sites - torch.where(first, 0, q)
    coordinates = table[length, addresses.masked_fill(~live, 0)].float().mul_(1.0 / 255)
    coordinates[..., 0] = first
    membership = (side.long()[..., None] >> shift) & 1
    return torch.cat((coordinates, membership.float()), -1).masked_fill(~live[..., None], 0)


def verify_plan(report):
    _, old, _, pairs = d.raw()
    folder = c.FOLDER
    rows = np.load(folder / "index.npy", allow_pickle=False)
    lengths = np.load(folder / "lengths.npy", allow_pickle=False)
    assert np.array_equal(rows["q"], old["q"]) and (rows["p"] <= old["p"]).all()
    assert (rows["count"] <= old["count"]).all()
    sizes = np.maximum(lengths, np.load(base.p.PRIVATE / "lengths.npy", allow_pickle=False))
    plan = []
    offsets = []
    for i, g in enumerate(report["passes"]):
        part = base.schedule(old, pairs, sizes, i)
        assert len(part) == g["count"] and base.signature(part) == g["signature"]
        plan.extend(part)
        offsets.append(len(plan))
    assert len(offsets) == 3
    return rows, plan, offsets


def witnesses():
    key = c.bank()
    basis = np.load(c.book.DATA / "observation.npy", mmap_mode="r", allow_pickle=False)
    assert basis.shape == (1 + 23814 + 55829, 384)
    return basis[key + 23815]


class Course:
    def __init__(self, device, pin):
        record = c.verify(pin)["summary"]
        rows, self.plan, self.epochs = verify_plan(record)
        self.device = device
        self.clean = base.Course(prior.START, device)
        self.clean.plan = self.plan
        self.rows = torch.from_numpy(rows.view("<u4").reshape(-1, 6).astype(np.int64)).to(device)
        self.vocabulary = record["entries"]
        assert self.vocabulary == len(self.clean.optics)

        def load(key, width=None, dtype="<i2"):
            shape = (-1,) if width is None else (-1, width)
            return transfer(c.FOLDER / key, dtype, shape, device)

        self.images = load("print")
        self.signs = torch.from_numpy(np.load(c.FOLDER / "signs.npy", allow_pickle=False)).to(device)
        self.sequences = load("phrases", base.WIDTH)
        self.owner = load("marks")
        self.side = load("matching")
        self.answers = load("answers", dtype="<i4")
        assert record["cells"] == len(self.images) == len(self.owner) == len(self.side)
        assert record["sites"] == len(self.answers)
        signs = torch.as_tensor(witnesses(), device=device, dtype=self.clean.optics.dtype)
        self.ink = torch.cat((self.clean.optics, signs), 0)
        assert len(self.ink) < 65536 and signs.shape == (52324, 384) and torch.isfinite(signs).all()
        self.position = torch.from_numpy(geometry()).to(device)
        self.shift = torch.arange(10, device=device)
        self.weights = torch.tensor(learning.LANGUAGE, device=device)

    def __getitem__(self, i):
        b = self.plan[i]
        ids = torch.as_tensor(b.ids, device=self.device, dtype=torch.long)
        rows = self.rows.index_select(0, ids)
        group, start, q, n, offset, count = rows.unbind(1)
        sites = self.clean.address[None, : b.width]
        total = (q + n)[:, None]
        live = sites < total
        at = (start[:, None] + sites).masked_fill(~live, 0)
        codes = (self.images[at].long() & 65535).masked_fill(~live, 0)
        visual = codes >= self.vocabulary
        marks = self.owner[at].long().masked_fill(~live, 0) | visual.long() * FLAG
        words = self.sequences[:, : b.tokens].index_select(0, ids).long()
        layout = structure(self.position, self.shift, self.side[at], sites, q[:, None], total, live)
        feature = base.Field(words, marks, self.ink[codes], layout, rows[:, 2:4].contiguous())
        ranks = self.clean.labels[None, : b.labels]
        unused = ranks >= count[:, None]
        gold = (
            self.answers[(offset[:, None] + ranks).masked_fill(unused, 0)].long().masked_fill(unused, -1)
        )
        trace = self.signs.index_select(0, ids).long()
        return feature, gold, b.pairs, self.weights[group], trace
