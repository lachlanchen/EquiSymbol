"""Keep the original training draws and try an alternative hand per row and class.

For a fixed label, a random offset makes an affine draw uniform on the 32-bit
ring. Different labels in a row may be correlated. The top two bits decide
replacement. Independent draws choose a raster by rejection, so no class pays
for having a number of witnesses that fails to divide a power of two.
"""

from __future__ import annotations
import numpy as np
from safetensors.torch import load_file
import torch

from research import observe_stream_hands as sensor
from research.stream_reading_batches import N

SEED = 1920783
RANGE = 2**32
MASK = RANGE - 1


def indices(labels, visible, tables, seeds, solo=False):
    if labels.ndim != 2 or visible.shape != labels.shape or seeds.shape != (len(labels), 8):
        raise ValueError("Use eight independent seeds per passage or isolated picture")
    index = labels.clamp_min(0)
    start, width = tables[index].unbind(-1)
    chance = 2 if solo else 1

    def word(n):
        return (index * seeds[:, 2 * n, None] + seeds[:, 2 * n + 1, None]) & MASK

    apply = visible & (labels >= 0) & (width > 0) & ((word(0) >> 30) < chance)
    width = width.clamp_min(1)
    limit = RANGE - (RANGE % width)
    sample = word(1)
    retry = (sample >= limit) & apply
    sample = torch.where(retry, word(2), sample)
    sample = torch.where(sample >= limit, word(3), sample)
    exhausted = apply & (sample >= limit)
    ids = start + sample % width
    return torch.where(apply, ids, 0), apply, retry, exhausted


def recount(labels, visible, tables, seeds, solo=False):
    out = []
    for row, read, rnd in zip(labels, visible, seeds, strict=True):
        result = []
        for value, keep in zip(row, read, strict=True):
            start, n = tables[max(0, value)]
            if (
                not keep
                or value < 0
                or n == 0
                or (rnd[0] * value + rnd[1]) % RANGE >= RANGE // (2 if solo else 4)
            ):
                result.append((0, False, False, False))
                continue
            for offset in [2, 4, 6]:
                candidate = (rnd[offset] * value + rnd[offset + 1]) % RANGE
                if candidate < n * (RANGE // n):
                    break
            result.append((start + candidate % n, True, offset > 2, candidate >= n * (RANGE // n)))
        out.append(result)
    return np.array(out, dtype=np.int64)


class Hand:
    def __init__(self, device):
        meta = np.fromfile(sensor.source.FOLDER / "rows.bin", sensor.source.RECORD)
        vectors = load_file(str(sensor.FILE))["observations"]
        assert vectors.shape == (len(meta), 384)
        labels = meta["label"].astype("i8")
        rank = np.argsort(labels, kind="stable")
        n = np.bincount(labels, minlength=N)
        self.tables = torch.tensor(np.stack([n.cumsum() - n, n], 1), device=device)
        self.vector = vectors[torch.from_numpy(rank)].to(device)
        self.family = torch.tensor(meta["family"][rank].astype("i8"), device=device)
        self.sum = torch.zeros(9, dtype=torch.long, device=device)
        self.random = torch.Generator(device=device).manual_seed(SEED)
        self.probes = []

    def draw(self, images, labels, solo, verify=False):
        visible = images.ne(0).any(-1)
        seeds = torch.randint(RANGE, (len(labels), 8), generator=self.random, device=labels.device)
        idx, applied, retry, fail = indices(labels, visible, self.tables, seeds, solo)
        substitute = self.vector[idx].float()
        ids = self.family[idx]
        delta = torch.stack(
            [((ids == i) & applied).sum() for i in range(4)]
            + [
                applied.sum() if solo else applied.new_zeros((), dtype=torch.long),
                retry.sum(),
                fail.sum(),
                idx.sum(),
                (idx * labels).sum(),
            ]
        )
        self.sum.add_(delta)
        result = torch.where(applied[..., None], substitute, images)
        if verify:
            expected = recount(
                labels.tolist(), visible.tolist(), self.tables.tolist(), seeds.tolist(), solo
            )
            assert np.array_equal(expected, torch.stack((idx, applied, retry, fail), -1).cpu().numpy())
            assert torch.equal(result[applied], self.vector[idx[applied]].float())
            assert torch.equal(result[~applied], images[~applied])
            self.probes.append(dict(solo=solo, positions=labels.numel(), replaced=int(applied.sum())))
        return result

    def mix(self, batch, verify=False):
        items, keep, solo, targets, trace = batch
        n = items.shape[0] * items.shape[1]
        pages = self.draw(items, targets[:n].reshape(items.shape[:2]), False, verify)
        shots = self.draw(solo, targets[n:].view(-1, 1), True, verify)
        return pages, keep, shots, targets, trace

    def report(self):
        sums = self.sum.tolist()
        assert sums[6] == 0 and sums[4] <= sum(sums[:4]) and len(self.probes) == 6
        return dict(
            seed=SEED,
            by_collection=dict(zip(sensor.source.NAMES, sums[:4], strict=True)),
            total=sum(sums[:4]),
            isolated=sums[4],
            rejection=sums[5],
            unresolved=sums[6],
            index_sum=sums[7],
            index_by_target=sums[8],
            replayed=self.probes,
        )
