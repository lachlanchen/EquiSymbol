"""The physical sequence, random ink assignment and update schedule."""

from collections import Counter
from hashlib import sha256
import math
from time import perf_counter
import sys

import numpy as np
import torch

from research.prepare_stream_reading_layer import FILES, PUBLIC, UNK, TYPE
from research.paint_stream_reading_layer import verify_plates
from research.observe_stream_reading_layer import PROTOCOL, PLATES, METHOD, FORMS
from research.stream_legend import write, sha, read
from research.emit_stream_inline import cpu, receipt

SEED = 928481
LIMIT = 6144
STEP = 16
ALONE = 256
N = 34840
ORDER = PUBLIC / "order.json"
HERE = "research/stream_reading_batches.py"


def rate(i, total):
    warm = max(1, total // 20)
    return 0.001 * (
        i / warm if i <= warm else 0.55 + 0.45 * math.cos(math.pi * (i - warm) / (total - warm))
    )


def buckets(info, fit, budget=LIMIT):
    rng = np.random.Generator(np.random.PCG64(SEED))
    lengths = info["n"].astype(np.int32)
    widths = (lengths + STEP - 1) // STEP * STEP
    assert widths.min() >= STEP and widths.max() <= 192
    parts = []
    for width in sorted(set(widths.tolist())):
        rows = np.flatnonzero(widths == width)
        n = budget // width
        if fit:
            rng.shuffle(rows)
        for j in range(0, len(rows), n):
            parts.append((int(width), rows[j : j + n]))
    if fit:
        rng.shuffle(parts)
    return parts


def trace(digest, w, ids):
    digest.update(np.asarray((w, len(ids)), dtype="<u4").tobytes())
    digest.update(ids.astype("<u4").tobytes())


def verify_schedule(order_pin):
    if not __debug__ or sha(ORDER) != order_pin or sha(METHOD) != PROTOCOL:
        raise ValueError("External schedule required")
    x = read(ORDER)
    assert x["script"] == sha(HERE) and x["protocol"] == PROTOCOL and x["plates"] == PLATES
    return x


class Sequence:
    def __init__(self, device, fit=True, budget=LIMIT):
        self.fit = fit
        self.device = device
        split = "fit" if fit else "dev"
        self.rows = np.load(FILES / (split + ".npy"), allow_pickle=False)
        self.plan = buckets(self.rows, fit, budget)
        self.location = torch.as_tensor(
            np.array([self.rows["offset"], self.rows["n"]], dtype=np.int64).T.copy(), device=device
        )
        x = np.fromfile(FILES / (split + ".u16"), dtype="<u2")
        self.corpus = torch.from_numpy(x.astype(np.int32)).to(device)
        self.random = torch.Generator(device=device).manual_seed(SEED + 51)

    def read(self, width, ids):
        loc = self.location.index_select(0, torch.as_tensor(ids, device=self.device))
        k = torch.arange(width, device=self.device)[None, :]
        keep = k < loc[:, 1, None]
        offset = k * keep + loc[:, 0, None]
        labels = self.corpus[offset].long()
        good = (labels != UNK) & keep
        return torch.where(good, labels, -100), keep

    def batch(self, width, ids, x, style):
        labels, keep = self.read(width, ids)
        device = self.device
        b = len(ids)

        def uniform(n, shape):
            return torch.randint(n, shape, device=device, generator=self.random)

        def compose(target, styles, forms):
            slot = style[styles, target.clamp_min(0)]
            features = x[forms, slot].float()
            erase = uniform(25, target.shape).eq(0)
            invisible = target.eq(-100) | erase
            features.masked_fill_(invisible[..., None], 0.0)
            # The sum is used in the trace only, and cannot affect the updates.
            mark = torch.stack(
                (slot.sum(), forms.sum(), (target * slot).sum(), (erase & target.ne(-100)).sum())
            )
            return features, mark

        styles = uniform(len(TYPE), (b, 1))
        styles = torch.where(uniform(8, labels.shape) == 0, uniform(len(TYPE), labels.shape), styles)
        views = uniform(FORMS, (b, 1)).expand_as(labels)
        used, fingerprint = compose(labels, styles, views)
        target = uniform(N, (ALONE, 1))
        solo, other = compose(target, uniform(len(TYPE), target.shape), uniform(FORMS, target.shape))
        truth = torch.cat((labels.flatten(), target.flatten()))
        return used, keep, solo, truth, fingerprint + other


def describe(rows, order):
    times = Counter()
    seen = np.zeros(len(rows), dtype=np.int32)
    digest = sha256()
    padded = 0
    for w, ids in order:
        trace(digest, w, ids)
        assert w % 16 == 0 and w * len(ids) <= LIMIT
        assert np.all((w - 16 < rows["n"][ids]) & (rows["n"][ids] <= w))
        times[w] += 1
        np.add.at(seen, ids, 1)
        padded += w * len(ids)
    assert np.all(seen == 1)
    return dict(
        steps=len(order),
        rows=len(rows),
        cells=int(rows["n"].sum()),
        padded=padded,
        extra=len(order) * ALONE,
        order=digest.hexdigest(),
        histogram=dict(sorted(times.items())),
    )


def main(paint, protocol):
    group = cpu()
    start = perf_counter()
    if (paint, protocol) != (PLATES, PROTOCOL) or sha(METHOD) != protocol or ORDER.exists():
        raise ValueError("First schedule only")
    verify_plates(paint)
    info = np.load(FILES / "fit.npy", allow_pickle=False)
    seq = buckets(info, True)
    metrics = describe(info, seq)
    # Rebuild with an independent bin traversal and list ordering operation.
    rng = np.random.Generator(np.random.PCG64(SEED))
    shuffled = []
    col = np.ceil(info["n"].astype("f8") / 16).astype("i4")
    for band in range(1, 13):
        ids = rng.permutation(np.nonzero(col == band)[0])
        for i in range(0, len(ids), 384 // band):
            shuffled.append((16 * band, ids[i : i + 384 // band]))
    for expected, j in zip(seq, rng.permutation(len(shuffled)), strict=True):
        assert expected[0] == shuffled[j][0] and np.array_equal(expected[1], shuffled[j][1])
    st = 0
    for part in np.array_split(info, 129):
        assert int(part[0]["offset"]) == st
        assert np.array_equal(part[1:]["offset"], part[:-1]["offset"] + part[:-1]["n"])
        st += int(part["n"].sum())
    assert st == (FILES / "fit.u16").stat().st_size // 2
    data = np.fromfile(FILES / "fit.u16", dtype="<u2")
    assert np.all((data < 34840) | (data == UNK))
    assert int((data == UNK).sum()) == 41531
    result = dict(
        script=sha(HERE),
        protocol=protocol,
        plates=paint,
        seed=SEED,
        budget=LIMIT,
        width=STEP,
        extra=ALONE,
        classes=N,
        forms=FORMS,
        passage=metrics,
        supervised=metrics["cells"] + metrics["extra"] - 41531,
        cost=receipt(group, start),
    )
    write(ORDER, result)
    print(sha(ORDER), metrics, result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
