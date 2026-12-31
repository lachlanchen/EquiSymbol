"""Use the fixed window schedule with the new private lesson root."""

import numpy as np
import torch
from research.reading_transfer.batches import transfer
from research.reading_windows import build, learning
from equisymbol import window_reader as m
from . import study as s
from .study import c

LIMIT = learning.LIMIT
ROOT = s.WORK / "practice"


# Keep the signed earlier learner intact. Only the on-disk structure is
# repeated here. Scheduling, packing, materialization and updates use its ABI.
class Lesson(learning.Lesson):
    def __init__(self, record, arm, device="cuda"):
        assert arm in build.ARMS
        root = ROOT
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
        self.present = tensor(
            np.load(file(root / "answerable.npy"), allow_pickle=False)
        )
        assert self.present.shape == (self.n,)
        assert self.present.dtype == torch.bool
        assert not (
            np.any(self.labels >= 0, axis=1)
            & ~self.present.cpu().numpy()[self.index[:, 5]]
        ).any()

    def batch_labels(self, step):
        return self.present.index_select(
            0, torch.as_tensor(step.documents, dtype=torch.long, device=self.device)
        )
