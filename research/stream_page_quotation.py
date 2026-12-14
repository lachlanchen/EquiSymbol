"""Recover and authenticate the question data using physical identities alone."""

from __future__ import annotations
from hashlib import sha256
from time import perf_counter
import sys

import numpy as np
import torch

from radial.stream_attention_transfer import COLUMNS, SIDE, positions
from radial.stream_image_pointer import Page, CELLS
from radial.stream_unlabelled_reader import CAMERA_SHA, CAMERA
from research import train_stream_attention_transfer as prior
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha, ROOT, EVIDENCE

PUBLIC = EVIDENCE / "page-encoder/questions"
HERE = ROOT / "page-encoder/questions"
METHOD = PUBLIC / "design.md"
RULE = "4dc2cac27db2f3bb30555f6d4086cbecae1633f6be17dc83880353c766522cc9"
DOC = PUBLIC / "material.json"
SCRIPT = "research/stream_page_quotation.py"
measurements = prior.loader
structure = measurements.struct
lens = prior.lens
material = lens.data
BATCH = measurements.BATCH


def contract():
    if not __debug__ or sha(METHOD) != RULE:
        raise ValueError("Use the fixed design")
    assert sha(CAMERA) == CAMERA_SHA
    prior.original.checks("image", prior.LENS, prior.POSITIONS, None)
    bindings = {
        p: sha(p)
        for p in [
            SCRIPT,
            "research/stream_pointer_batches.py",
            structure.MODULE,
            "research/train_stream_attention_transfer.py",
            "research/train_stream_image_pointer.py",
            "radial/stream_image_pointer.py",
            "radial/stream_attention_transfer.py",
            "radial/stream_pointer_vision.py",
            "radial/stream_unlabelled_reader.py",
            "radial/stream_typebank.py",
            "radial/stream_reading_pixels.py",
            "research/emit_stream_inline.py",
            "research/stream_legend.py",
        ]
    }
    return dict(
        source=prior.original.MATERIAL,
        measurements=prior.LENS,
        positions=prior.POSITIONS,
        camera=CAMERA_SHA,
        plan=RULE,
        code=bindings,
    )


def rows():
    roster, cells = material.rows()
    labels = np.fromfile(material.DIR / "positions", "<u4")
    optics = np.load(lens.DIR / "bank.npy", allow_pickle=False)
    layout = np.memmap(structure.FILE, "u1", "r").reshape(-1, 48)
    if not (
        len(roster) == 67442
        and len(cells) == len(layout) == 44346941
        and optics.shape == (10832, 384)
        and np.isfinite(optics).all()
        and optics.dtype == np.float16
        and not optics[0].any()
    ):
        raise ValueError("Unexpected visual input")
    assert cells.min() > 0 and cells.max() < len(optics)
    return roster, cells, labels, optics, layout


def chapters(roster):
    schedule = measurements.plans(roster)
    lengths = roster["question"].astype(int) + roster["page"]
    order = [measurements.fingerprint(s) for s in schedule]
    counts = []
    for epoch in schedule:
        ids = np.concatenate([ix for size, ix in epoch])
        assert all(lengths[ix].max() <= size <= CELLS and 1 <= len(ix) <= BATCH for size, ix in epoch)
        counts.append(
            dict(
                updates=len(epoch),
                presentations=len(ids),
                cells=int(lengths[ids].sum()),
                padded=sum(size * len(ix) for size, ix in epoch),
            )
        )
    assert len(counts) == 5 and len(set(order)) == 5
    assert all(x == counts[0] for x in counts)
    totals = {k: sum(x[k] for x in counts) for k in counts[0]}
    assert (
        totals["cells"] == 270989925 and totals["presentations"] == 433430 and totals["updates"] == 13575
    )
    return schedule, dict(order=order, per_epoch=counts[0], total=totals)


def clean(columns):
    return np.ascontiguousarray(columns[:, COLUMNS])


def prepare(pin):
    initial = perf_counter()
    root = cpu()
    if pin != RULE or DOC.exists():
        raise ValueError("Must have the original unexecuted specification")
    c = contract()
    roster, cells, labels, optics, layout = rows()
    splits = np.bincount(roster["task"].astype(int)).tolist()
    assert splits == [57820, 9622]
    _, order = chapters(roster)
    base = target = 0
    h = sha256()
    for i, row in enumerate(roster):
        q, p = int(row["question"]), int(row["page"])
        n = q + p
        count = int(row["count"])
        assert row["keys"] == base and row["start"] == target and count >= 1
        keys = cells[base : base + n]
        sequence = positions(keys, q)
        observed = clean(layout[base : base + n])
        if not np.array_equal(sequence, observed):
            raise ValueError("Physical features differ at row " + str(i))
        h.update(sequence.tobytes())
        base += n
        target += count
        if not (i + 1) % 12000:
            print(i + 1, base, target, round(perf_counter() - initial, 2), flush=True)
    assert base == len(cells) and target == len(labels)
    for a in range(0, len(roster), 256):
        measurements.labels(roster[a : a + 256], CELLS, labels)
    v = dict(
        languages=splits,
        families=int(len(np.unique(roster["family"]))),
        requests=len(roster),
        cells=len(cells),
        sites=len(labels),
        optics=list(optics.shape),
        blank=0,
        layout=list(COLUMNS),
        measured_bytes=SIDE * len(cells),
        reconstructed=h.hexdigest(),
        schedule=order,
        bindings=c,
        cost=receipt(root, initial),
    )
    assert v["cost"]["swap_bytes"] == 0
    write(DOC, v)
    print(sha(DOC), splits, order["total"], v["cost"], flush=True)


def verify(pin):
    if not pin or sha(DOC) != pin:
        raise ValueError("Need the external material pin")
    meta = read(DOC)
    assert meta["bindings"] == contract()
    return meta


class Cache:
    """Keep only the bank, physical addresses and independently reconstructible features."""

    def __init__(self, pin, device):
        self.meta = verify(pin)
        self.roster, keys, self.labels, bank, projection = rows()
        schedule, desc = chapters(self.roster)
        assert desc == self.meta["schedule"]
        self.epochs = schedule
        self.device = device
        self.bank = torch.from_numpy(bank).to(device)
        self.keys = torch.from_numpy(keys.astype("i4")).to(device)
        self.layout = torch.empty((len(keys), SIDE), device=device, dtype=torch.uint8)
        step = 256 * 1024
        h = sha256()
        for a in range(0, len(keys), step):
            block = clean(projection[a : a + step])
            h.update(block.tobytes())
            self.layout[a : a + step].copy_(torch.from_numpy(block))
        assert h.hexdigest() == self.meta["reconstructed"]
        self.arange = torch.arange(CELLS, device=device)[None]

    def get(self, t, order):
        rows = self.roster[order]
        targets = measurements.labels(rows, t, self.labels)
        data = np.column_stack([rows[k] for k in ("question", "page", "keys")]).astype(np.int64)
        sizes = torch.from_numpy(data).to(self.device, non_blocking=True)
        here = self.arange[:, :t]
        valid = here < sizes[:, :2].sum(1, keepdim=True)
        offsets = (here + sizes[:, 2:3]).masked_fill(~valid, 0)
        raw = self.keys[offsets].masked_fill(~valid, 0)
        layout = self.layout[offsets].masked_fill(~valid[..., None], 0)
        return (
            Page(raw, layout, None, sizes[:, :2]),
            torch.from_numpy(targets).to(self.device, non_blocking=True),
        )


if __name__ == "__main__":
    prepare(*sys.argv[1:])
