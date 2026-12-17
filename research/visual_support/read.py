"""Observe each training request once with the existing frozen reader."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

from equisymbol.phrase_reader import Reader, Field
from equisymbol.phrase_runs import Lexicon
from equisymbol.phrase_system import load_part
from equisymbol.visual_support import WIDTH, observe
from research.reading_transfer import batches
from research.stream_legend import read
from research.visual_evidence import project
from . import course as c


BATCH = 32


def restore(device):
    spec = read(c.BASE)

    def source(k):
        file = spec["files"][k]
        p = c.BASE.parent / file["path"]
        c.pin(p, file["sha256"])
        return p

    info = read(source("phrases"))
    vocab = Lexicon(info["keys"], info["scores"])
    reader = Reader(len(info["scores"]))
    return load_part(reader, load_file(str(source("reader")))).to(device), vocab


@dataclass
class Data:
    x: torch.Tensor
    concentration: torch.Tensor
    language: torch.Tensor
    gold: torch.Tensor
    sites: torch.Tensor
    y: torch.Tensor


def labelled(x, concentration, language, gold, sites):
    if not (x.isfinite().all() and (concentration > 0).all() and (concentration <= 1.00001).all()):
        raise ArithmeticError("Nonfinite visual readings")
    y = torch.where(gold < 0, 2, (sites != gold).long())
    return Data(x, concentration, language, gold, sites, y)


class Course:
    def __init__(self, part, projection, lexicon, device):
        place = project.BASE / part
        rows = np.fromfile(place / "index", c.paths.INDEX)
        assert len(rows) == c.SIZES[part] and (rows["count"] == 1).all()
        ink = np.memmap(place / "keys", "<u2", "c")
        addr = projection["address"]
        owners = np.empty(len(ink), "<i2")
        codes = np.ones((len(rows), 966), "<i2")
        sizes = np.empty(len(rows), np.int64)
        # Use the existing physical segmentation. Keep both the local index
        # (for its optical row) and the new visual address (for grouping).
        for start in range(0, len(rows), 2048):
            subset = rows[start : start + 2048]
            qp = np.stack([subset["q"], subset["p"]], axis=1)
            a = int(subset[0]["start"])
            b = a + int(qp.sum())
            groups = lexicon.group(addr[ink[a:b]], qp)
            assert groups.owners.max() < 32768 and groups.words.max() < 32768
            owners[a:b] = groups.owners
            codes[start : start + len(subset)] = groups.words
            sizes[start : start + len(subset)] = groups.lengths
        assert b == len(ink)
        ids = np.arange(len(rows)) if part == "train" else projection["calibration"]
        self.queries = rows[ids].copy()
        self.n = len(ids)
        self.plan = []
        lengths = (rows["q"] + rows["p"])[ids]
        for ix in np.array_split(np.lexsort((lengths, sizes[ids])), (len(ids) + BATCH - 1) // BATCH):
            self.plan.append((ix, int(lengths[ix].max()), int(sizes[ids[ix]].max())))
        self.device = device

        def tensor(a):
            return torch.from_numpy(a).to(device)

        self.ink = tensor(ink.view("<i2"))
        self.shape = tensor(owners)
        self.words = tensor(codes[ids])
        self.layout = batches.transfer(place / "layout", "u1", (-1, 18), device)
        assert self.layout.size(0) == len(ink)
        self.optics = tensor(np.load(project.BASE / "bank.npy", allow_pickle=False))
        self.rows = tensor(self.queries.view("<u4").reshape(-1, 6).astype(np.int64))
        self.stops = torch.arange(960, device=device)
        self.gold = tensor(np.fromfile(place / "sites", "<i4")[self.queries["address"]].astype("i8"))
        assert self.n == sum(map(lambda p: len(p[0]), self.plan)) and int(self.ink.min()) > 0

    def batch(self, k):
        ix, t, w = self.plan[k]
        ids = torch.as_tensor(ix, device=self.device, dtype=torch.long)
        rows = self.rows.index_select(0, ids)
        n = rows[:, 2:4].contiguous()
        j = self.stops[None, :t]
        pad = j >= n.sum(1, keepdim=True)
        at = (rows[:, 1:2] + j).masked_fill(pad, 0)
        flags = self.shape[at].masked_fill(pad, 0).long()
        keys = self.ink[at].masked_fill(pad, 0).long()
        return ids, Field(
            self.words[:, :w].index_select(0, ids).long(),
            flags,
            self.optics[keys],
            self.layout[at].float().mul_(1 / 255),
            n,
        )


@torch.no_grad()
def extract(reader, lesson):
    x = torch.empty((lesson.n, WIDTH), device=lesson.device)
    site = torch.full((lesson.n,), -1, dtype=torch.long, device=lesson.device)
    p = torch.empty(lesson.n, device=lesson.device)
    start = perf_counter()
    for k in range(len(lesson.plan)):
        ids, f = lesson.batch(k)
        out = observe(reader, f)
        x[ids] = out.features
        p[ids] = out.concentration
        first = out.site // 96 - f.sizes[:, 0]
        site[ids] = first * 96 + out.site % 96
        if k % 500 == 0:
            print(
                "read",
                k,
                len(lesson.plan),
                float(out.concentration.mean()),
                round(perf_counter() - start, 3),
                flush=True,
            )
    assert (site >= 0).all() and (site // 96 + site % 96 < lesson.rows[:, 3]).all()
    return labelled(x, p, lesson.rows[:, 0], lesson.gold, site)
