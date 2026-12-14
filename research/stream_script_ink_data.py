"""Recover paired pixels in the order committed before either training run."""

from __future__ import annotations
from hashlib import sha256
import numpy as np
import torch
from research import prepare_stream_script_ink as plan
from radial.stream_script_ink import SENSOR, images
from research.train_stream_sign import mesh, jitter


def stored(key):
    return np.load(plan.FOLDER / (key + ".npy"), allow_pickle=False)


def data(doc):
    approved = stored("approved")
    labels = stored("labels")
    styles = stored("styles")
    source = plan.source.FOLDER
    raw = np.memmap(source / "planes.bin", dtype=np.uint8, mode="r").reshape(-1, SENSOR)
    cut = len(raw)
    records = np.memmap(source / "rows.bin", dtype=plan.source.RECORD, mode="r")
    assert len(records) == cut and np.array_equal(records["label"], labels[:cut])
    assert np.array_equal(1 + (records["family"] != 0), styles[:cut]) and not styles[cut:].any()
    paint = np.empty((approved.sum(), SENSOR), dtype=np.uint8)
    old, actual = 0, 0
    for _, idx, pixels in plan.printed():
        use = approved[old : old + len(idx)]
        new = actual + use.sum()
        paint[actual:new] = pixels[use]
        assert np.array_equal(labels[cut + actual : cut + new], idx[use])
        old += len(idx)
        actual = new
    assert old == len(approved) and actual == len(paint)
    assert (
        len(labels) == len(styles) == doc["count"] == cut + actual
        and sha256(paint).hexdigest() == doc["print_sha256"]
    )
    return raw, paint, labels, styles


class Batch:
    def __init__(self, doc, device):
        raw, paint, labels, styles = data(doc)
        self.grid = mesh(device)
        self.pixels = torch.empty((doc["count"], SENSOR), device=device, dtype=torch.uint8)
        for start in range(0, len(raw), 32768):
            stop = min(start + 32768, len(raw))
            self.pixels[start:stop].copy_(torch.from_numpy(raw[start:stop].copy()))
        self.pixels[len(raw) :].copy_(torch.from_numpy(paint))
        self.labels = torch.from_numpy(labels.astype("i8")).to(device)
        self.styles = torch.from_numpy(styles.astype("i8")).to(device)
        self.ids = stored("order")
        assert self.ids.shape == (plan.STEPS, plan.BATCH)
        self.plan = torch.from_numpy(self.ids).to(device)
        self.draws = sha256()

    def __call__(self, step):
        self.draws.update(self.ids[step])
        j = self.plan[step]
        x = images(self.pixels.index_select(0, j))
        y = jitter(x, self.grid)
        return (
            y.contiguous(memory_format=torch.channels_last),
            self.labels.index_select(0, j),
            self.styles.index_select(0, j),
        )
