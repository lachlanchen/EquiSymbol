"""Use actual camera output only. Isolate the direction column from answer labels."""

from hashlib import sha256
import numpy as np
from equisymbol.document_eye import observe
from research.document_eye import streams, atlas
from .study import c, z


def unique(items):
    hashes = set()
    for item in items:
        if item["sha"] in hashes:
            continue
        hashes.add(item["sha"])
        if item["seen"]:
            yield item


class Training:
    def __init__(self, pin):
        d = z.read("streams", pin)
        self.units = list(unique(z.lines(d, streams.PAGES)))
        self.visual = atlas.as_map(d, streams.SENSE, "<f4", (-1, observe.CHANNELS))
        self.assigned = atlas.as_map(d, streams.TARGET, "<i2", (-1, 2))
        self.sizes = np.asarray([u["seen"] for u in self.units], np.int32)

    def item(self, i):
        info = self.units[i]
        start, off, n = info["visual"], info["target"], info["seen"]
        return self.visual[start : start + n], self.assigned[off : off + n, 0]

    def inspect(self):
        numbers = np.zeros(atlas.SIZE, np.int64)
        correct = allowed = 0
        ledger = sha256()
        for i, u in enumerate(self.units):
            x, actual = self.item(i)
            assert x.shape == (u["seen"], observe.CHANNELS)
            assert c.digest(x.tobytes()) == u["stream"]
            a = u["target"]
            assert c.digest(self.assigned[a : a + len(x)].tobytes()) == u["assignments"]
            ledger.update(bytes.fromhex(u["sha"] + u["stream"] + u["assignments"]))
            marked = actual >= 0
            numbers += np.bincount(actual[marked], minlength=len(numbers))
            valid = x[:, : observe.K] == actual[:, None]
            correct += int((marked & valid[:, 0]).sum())
            allowed += int((marked & valid.any(1)).sum())
        return numbers, dict(
            pages=len(self.units),
            positions=int(self.sizes.sum()),
            assigned=int(numbers.sum()),
            distinct=int(np.count_nonzero(numbers)),
            first=correct,
            proposed=allowed,
            order=ledger.hexdigest(),
        )

    def batch(self, indices):
        size = self.sizes[indices]
        width = (int(size.max()) + 7) // 8 * 8
        x = np.zeros((len(size), width, observe.CHANNELS), np.float32)
        label = np.full(x.shape[:2], -1, np.int64)
        for j, i in enumerate(indices):
            p, t = self.item(i)
            x[j, : len(t)] = p
            label[j, : len(t)] = t
        active = np.arange(width)[None, :] < size[:, None]
        return x, active, label
