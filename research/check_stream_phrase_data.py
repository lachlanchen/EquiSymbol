"""Reconstruct every requested title, pixel input, and optimizer schedule."""

from __future__ import annotations

from hashlib import sha256
import random
import sys
import time
import torch
import numpy as np
from safetensors.torch import load_file
from research.stream_phrase_data import (
    PUB,
    SEED,
    DIR,
    EPOCHS,
    TRAIN,
    Finder,
    verify,
    sources,
    sha,
    write,
    Tiles,
)
from research.check_stream_spot_data import count_spans
from research.stream_spot_data import BATCH
from research.emit_stream_inline import cpu, receipt

AUDIT = PUB / "verification.json"


def bitmap():
    tiles = Tiles.load()
    with np.load(DIR / "palette.npz") as r:
        letter = list(map(chr, r["chars"]))
        ink = r["ink"]
    key = sha256(b"folio/1")
    for c, u in zip(letter, ink, strict=True):
        col = tiles.tile(c)
        assert col.shape == (32, 32)
        observed = 1.0 - col.astype(np.float64).reshape(16, 2, 16, 2).mean((1, 3)) / 255.0
        assert np.array_equal(u, observed.flatten().astype(np.float32))
        frame = np.full((32, 32, 4), 255, dtype=np.uint8)
        frame[:, :, :3] = col[:, :, None]
        key.update(sha256(b"\x20\0\0\0" * 2 + frame.tobytes()).digest())
    return letter, key.hexdigest()


def batches(rows, name, e):
    indices = sorted(range(len(rows)), key=lambda j: (int(rows[j][1]) - 1) // 16)
    batches = {}
    for j in indices:
        width = ((int(rows[j][1]) - 1) // 16 + 1) * 16
        batches.setdefault(width, []).append(j)
    rng = random.Random(SEED + e)
    parts = []
    for width, items in batches.items():
        if name == "fit":
            rng.shuffle(items)
        parts.extend((width, items[i : i + BATCH]) for i in range(0, len(items), BATCH))
    if name == "fit":
        rng.shuffle(parts)
    with np.load(DIR / f"{name}{e}.npz") as data:
        sizes = data["shape"]
        order = data["order"]
    n = 0
    for (width, cases), row in zip(parts, sizes.tolist(), strict=True):
        assert row == [width, n, len(cases)] and cases == order[n : n + len(cases)].tolist()
        n += len(cases)
    assert n == len(order) == len(rows)
    return len(parts)


def audit(name, letters, forbidden, expected):
    with np.load(DIR / f"{name}.npz") as data:
        rows, cells, labels = (data[k] for k in ("row", "cells", "valid"))
    chart = set()
    words = sha256()
    at = target = 0
    for i, n, k, base, total in rows.tolist():
        assert at == i and target == base and 0 < k <= n <= 256 and total > 0
        q = "".join(letters[u] for u in cells[i : i + n].tolist())
        assert sha256(q[:k].encode()).hexdigest() not in forbidden
        spans = labels[base : base + total].tolist()
        a, b = spans[0]
        w = q[a : b + 1]
        assert 1 <= len(w) <= 96 and count_spans(q[:k], q[k:], w) == spans
        words.update(w.encode() + b"\0")
        chart.add(w)
        at += n
        target += total
    assert (
        at == len(cells) == expected["cells"]
        and len(rows) == expected["questions"]
        and target == len(labels)
    )
    sizes = [batches(rows, name, e) for e in range(EPOCHS if name == "fit" else 1)]
    assert sizes == expected["applications"]
    return chart, dict(
        distinct=len(chart), spans=target, rows=len(rows), steps=sizes, titles=words.hexdigest()
    )


def main(pin):
    t = time.perf_counter()
    cg = cpu()
    r = verify(pin)
    assert not AUDIT.exists()
    torch.manual_seed(SEED)
    net = Finder()
    source = load_file(DIR / "initial.safetensors")
    for k, v in net.state_dict().items():
        assert torch.equal(v, source[k])
    letters, digest = bitmap()
    assert digest == r["palette"]["pixels"]
    seen = set()
    reports = {}
    _, forbidden = sources()
    for k in TRAIN:
        seen_k, reports[k] = audit(k, letters, forbidden, r["scheduled"][k])
        assert not seen_k & seen
        seen.update(seen_k)
    write(
        AUDIT,
        dict(
            data=pin,
            program=sha(__file__),
            alphabet=len(letters),
            digest=digest,
            split=reports,
            resources=receipt(cg, t),
        ),
    )
    print("validated", sha(AUDIT), reports, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
