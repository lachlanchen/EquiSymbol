"""Reconstruct supervised occurrences, schedules and both glyph signatures."""

import hashlib
import time
import random
import sys
import struct
import numpy as np
import torch
from safetensors.torch import load_file
from research.stream_spot_data import (
    DIR,
    SEED,
    TRAIN,
    EPOCHS,
    BATCH,
    PUB,
    verify,
    WIDTH,
    sources,
    Finder,
)
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt
from radial.stream_raster import Tiles

OUTPUT = PUB / "checks.json"


def count_spans(question, subject, head):
    out = []
    for field, s in [(question, 0), (subject, len(question))]:
        j = 0
        while head in field[j:]:
            a = field.index(head, j)
            out.append([s + a, s + a + len(head) - 1])
            j = a + 1
    return out


def inspect(split, chart, expected, held):
    with np.load(DIR / (split + ".npz")) as raw:
        rows = raw["row"]
        symbols = raw["cells"]
        labels = raw["valid"]
    assert len(rows) == expected["questions"] and len(symbols) == expected["cells"]
    offset = 0
    hits = 0
    unique = set()
    groups = hashlib.sha256()
    for entry in rows.tolist():
        i, n, k, j, count = entry
        assert i == offset and j == hits and 0 < k <= n <= 256
        source = "".join(chart[ix] for ix in symbols[i : i + n].tolist())
        q = source[:k]
        assert hashlib.sha256(q.encode()).hexdigest() not in held
        targets = labels[j : j + count].tolist()
        a, b = targets[0]
        key = source[a : b + 1]
        assert 0 < len(key) <= WIDTH and count_spans(q, source[k:], key) == targets
        unique.add(key)
        groups.update(key.encode() + b"\0")
        offset += n
        hits += count
    assert hits == len(labels) and offset == len(symbols)
    for e in range(EPOCHS if split == "fit" else 1):
        with np.load(DIR / (split + str(e) + ".npz")) as schedule:
            indices = schedule["order"]
            dims = schedule["shape"]
        assert (np.sort(indices) == np.arange(len(rows))).all() and len(indices) == len(rows)
        assert np.array_equal(np.cumsum(dims[:, 2]) - dims[:, 2], dims[:, 1])
        assert dims[:, 2].max() <= BATCH and dims[:, 2].min() > 0
        limits = np.repeat(dims[:, 0], dims[:, 2])
        assert np.array_equal(limits, (rows[indices, 1] + 15) // 16 * 16)
        buckets = {}
        for k, label in enumerate(((rows[:, 1] + 15) // 16).tolist()):
            buckets.setdefault(label, []).append(k)
        rng = random.Random(SEED + e)
        batches = []
        for bkey in sorted(buckets):
            entries = buckets[bkey]
            if split == "fit":
                rng.shuffle(entries)
            batches.extend([entries[i : i + BATCH] for i in range(0, len(entries), BATCH)])
        if split == "fit":
            rng.shuffle(batches)
        assert [i for b in batches for i in b] == indices.tolist()
    return dict(
        rows=len(rows), targets=hits, order=groups.hexdigest(), epochs=e + 1, distinct=len(unique)
    ), unique


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    r = verify(pin)
    assert __debug__ and not OUTPUT.exists()
    torch.manual_seed(SEED)
    first = Finder().state_dict()
    second = load_file(DIR / "initial.safetensors")
    assert list(sorted(first)) == list(sorted(second))
    for name, ten in first.items():
        assert torch.equal(ten, second[name])
    atlas = Tiles.load()
    with np.load(DIR / "palette.npz") as data:
        letters = [chr(i) for i in data["chars"].tolist()]
        hashes = data["code"]
        pictures = data["ink"]
    frame = hashlib.sha256(b"folio/1")
    seq = np.arange(64)
    signs = np.array([(-1) ** k.bit_count() / 8 for k in range(64)])
    for c, ink, code in zip(letters, pictures, hashes, strict=True):
        x = atlas.tile(c)
        rgba = np.empty((32, 32, 4), np.uint8)
        rgba[:, :, :3] = x[:, :, None]
        rgba[:, :, 3] = 255
        key = hashlib.sha256(struct.pack("<II", 32, 32) + rgba.tobytes()).digest()
        frame.update(key)
        idx = int.from_bytes(key[:3], "big")
        v = np.concatenate([signs[seq & ((idx >> shift) % 64)] for shift in (18, 12, 6, 0)])
        assert np.array_equal(v, code)
        expected = 1 - x.astype(float).reshape(16, 2, 16, 2).mean((1, 3)) / 255
        assert np.array_equal(expected.astype(np.float32).ravel(), ink)
    assert frame.hexdigest() == r["palette"]["pixels"]
    _, blocked = sources()
    log = {}
    seen = set()
    for split in TRAIN:
        log[split], keys = inspect(split, letters, r["scheduled"][split], blocked)
        assert seen.isdisjoint(keys)
        seen.update(keys)
    write(
        OUTPUT,
        dict(
            data=pin,
            program=sha(__file__),
            literals=len(letters),
            pixel_set=frame.hexdigest(),
            initial=len(first),
            splits=log,
            resources=receipt(cg, start),
        ),
    )
    print("verified", sha(OUTPUT), log)


if __name__ == "__main__":
    main(sys.argv[1])
