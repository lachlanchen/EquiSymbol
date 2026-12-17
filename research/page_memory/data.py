"""Join run addresses to existing scan tensors. No labels in the network input."""

from __future__ import annotations
import numpy as np
import torch
from equisymbol.page_memory import Scan, base_weight, Field
from equisymbol.phrase_runs import WIDTH
from research.document_reading import course
from .prepare import DATA


def run_width(n):
    if not 1 <= n <= WIDTH:
        raise ValueError("Run width out of bounds")
    return min(WIDTH, 32 * ((n + 31) // 32))


def physical(raw, bank, words, run_ids, mass, requests, count):
    features = bank[raw.keys].float()
    f = Field(words, run_ids, features, raw.marks.float() / 255, raw.sizes)
    return Scan(f, raw.xy.float() / 127, mass, requests, count)


class PageData(course.Course):
    def __init__(self, device):
        super().__init__(device)

        def attach(name, shape):
            a = np.memmap(DATA / name, "<i2", mode="c").reshape(shape)
            return torch.from_numpy(a).to(device)

        self.owners = attach("owners.i16", self.keys.shape)
        self.words = attach("words.i16", (len(self.windows), WIDTH))
        self.lengths = np.fromfile(DATA / "lengths.i16", "<i2")
        assert len(self.lengths) == len(self.windows)
        assert (self.bank[0] == 0).all()

    def indexes(self, item):
        query = self.queries[list(item.views)]
        inc = np.arange(item.windows)
        start = query[:, 0]
        counts = query[:, 1]
        index = inc + np.repeat(start - counts.cumsum() + counts, counts)
        n = run_width(int(self.lengths[index].max()))
        return index, n

    def scan(self, item):
        # The original collator retains all windows of each document.
        batch = super().batch(item)
        index, n = self.indexes(item)
        which = torch.from_numpy(index).to(self.device)
        starts = torch.from_numpy(self.windows[index, 0]).to(self.device)
        f = batch.field
        j = self.cols[None, : item.width]
        holes = j >= f.sizes.sum(1, keepdim=True)
        addresses = (j + starts[:, None]).masked_fill(holes, 0)
        runs = self.owners[addresses].masked_fill(holes, 0)
        active = self.words.index_select(0, which)[:, :n].long()
        mass = base_weight(f.sizes, item.width, batch.offsets)
        scan = physical(f, self.bank, active, runs, mass, batch.owners, batch.cases)
        return scan, batch
