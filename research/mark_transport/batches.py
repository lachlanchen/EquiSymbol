"""Paired training pages. Original and altered layouts have a common batch shape."""

from __future__ import annotations

import numpy as np
import torch
from equisymbol.phrase_runs import WIDTH
from radial.stream_attention_transfer import SIDE
from research.reading_transfer import batches
from research.question_change import paths as d
from research.visual_phrases import learning as base
from research.evidence_geometry import train as original, learning
from . import course as c

COURSE = "067f1f07f06cabc8c4403c182c2a59f21354dd885c537c962eedb9aa4ac83e6a"


def plan(summary):
    """Use the longer of both views when grouping requests for either condition."""
    altered = np.load(c.HOME / "index.npy", allow_pickle=False)
    sizes = np.load(c.HOME / "lengths.npy", allow_pickle=False)
    index = np.fromfile(d.COURSE / "index", d.INDEX)
    pairs = np.load(d.COURSE / "pairs.npy", allow_pickle=False)
    ids = altered["original"]
    assert np.array_equal(ids, pairs.ravel()) and len(ids) == summary["questions"] == 2 * d.PAIRS
    rows = index[ids].copy()
    assert (rows["q"] + rows["p"]).sum() == summary["old_cells"]
    assert (altered["p"] <= rows["p"]).all() and (altered["count"] <= rows["count"]).all()
    old = np.load(base.p.PRIVATE / "lengths.npy", allow_pickle=False)[ids]
    lengths = np.maximum(sizes, old)
    local_pairs = np.arange(len(ids)).reshape(-1, 2)
    grouped = base.schedule(rows, local_pairs, lengths, 0)
    rng = c.streams()[2]
    # Reorder pairs in each group and the two full passes independently.
    prepared = []
    for batch in grouped:
        order = rng.permutation(batch.pairs)
        arranged = np.asarray(batch.ids).reshape(-1, 2)[order]
        assert np.all(arranged[:, 1] == arranged[:, 0] + 1)
        prepared.append(
            base.Pack(
                tuple(arranged.ravel().tolist()), batch.pairs, batch.width, batch.tokens, batch.labels
            )
        )
    sequence = []
    for i, j in zip(rng.permutation(len(grouped)), rng.permutation(len(grouped)), strict=True):
        sequence.extend([(prepared[i], False), (prepared[j], True)])
    return altered, sequence


class Course:
    def __init__(self, device):
        report = c.verify(COURSE)
        self.original = base.Course(original.START, device)
        rows, self.sequence = plan(report["counts"])
        self.roster = dict(
            plain=base.signature([entry for entry, swap in self.sequence if not swap]),
            transformed=base.signature([entry for entry, swap in self.sequence if swap]),
            steps=len(self.sequence),
            counts=report["counts"],
        )
        self.original.plan = [
            base.Pack(
                tuple(int(rows["original"][i]) for i in b.ids), b.pairs, b.width, b.tokens, b.labels
            )
            for b, _ in self.sequence
        ]

        def load(f, typ="<i2", width=None):
            shape = (-1,) if width is None else (-1, width)
            return batches.transfer(c.HOME / f, typ, shape, device)

        self.rank = load("map")
        self.ink = load("ink")
        self.layout = load("layout", "u1", SIDE)
        self.owner = load("owners")
        self.words = load("words", "<i2", WIDTH)
        self.answers = load("spans", "<i4")
        self.rows = torch.tensor(rows.view("<i8").reshape(-1, len(c.INDEX)), device=device)
        self.factor = torch.tensor(learning.LANGUAGE, device=device)
        self.device = device
        assert self.rank.numel() == report["counts"]["old_cells"]
        assert len(self.ink) == len(self.layout) == len(self.owner) == report["counts"]["cells"]
        assert len(self.words) == len(rows) and len(self.answers) == report["counts"]["targets"]
        assert (
            report["counts"]["changed_pairs"] == d.PAIRS and not report["counts"]["targets_shared_after"]
        )

    def batch(self, index, alternate):
        src = self.original
        intact, targets, n = src[index]
        b, change = self.sequence[index]
        ids = torch.tensor(b.ids, device=self.device, dtype=torch.long)
        rx = self.rows.index_select(0, ids)
        row, first, offset, span, head, count, _ = rx.unbind(1)
        factor = self.factor[src.rows.index_select(0, row)[:, 0]]
        if not (alternate and change):
            return intact, intact, targets, n, factor, None
        q, length = intact.sizes.unbind(1)
        site = src.address[None, : b.width]
        prev = site < (q + length)[:, None]
        live = site < (q + span)[:, None]
        mapped = self.rank[(first[:, None] + site).masked_fill(~prev, 0)].long().masked_fill(~prev, 0)
        k = (offset[:, None] + site).masked_fill(~live, 0)
        glyph = self.ink[k].masked_fill(~live, 0).long()
        next_field = base.Field(
            self.words[:, : b.tokens].index_select(0, ids).long(),
            self.owner[k].masked_fill(~live, 0).long(),
            src.optics[glyph],
            self.layout[k].float().mul_(1 / 255),
            torch.stack((q, span), 1),
        )
        a = src.labels[None, : b.labels]
        pad = a >= count[:, None]
        gold = self.answers[(a + head[:, None]).masked_fill(pad, 0)].long().masked_fill(pad, -1)
        return intact, next_field, gold, n, factor, mapped
