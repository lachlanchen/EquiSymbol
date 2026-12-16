"""Prepare the deployed 384-dimensional optical field and exact page match channels."""

from __future__ import annotations

from time import perf_counter
import sys
import numpy as np
import torch
from PIL import Image

from equisymbol.visual_cache import Table, references
from radial.stream_attention_transfer import positions, SIDE
from radial.stream_folio import Glyph
from radial.stream_unlabelled_reader import camera
from research.visual_language import cache
from research.stream_legend import read, write, sha
from . import archives, corpus, batches

RULE = "7b1d9163fd79a42323cb210135686e234516a458c8087d304698c80ce7271600"
BANK = archives.PRIVATE / "visual.npy"
LAY = archives.PRIVATE / "layout"
OUT = archives.PUBLIC / "geometry.json"
CODE = (
    "research/reading_transfer/geometry.py",
    "research/reading_transfer/batches.py",
    "radial/stream_attention_transfer.py",
    "radial/stream_pointer_vision.py",
    "equisymbol/visual_cache.py",
)


def signature(data, table):
    if sha(archives.PUBLIC / "training.md") != RULE:
        raise ValueError("Training protocol changed")
    r = corpus.verified(data)
    t = cache.audit(table)
    return dict(
        population=data,
        table=table,
        protocol=RULE,
        code={k: sha(k) for k in CODE},
        rows=r["cohort"]["rows"],
        glyphs=r["cohort"]["optical"]["glyphs"],
        source=t["table"],
    )


def verify(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Use the externally authenticated geometry")
    r = read(OUT)
    b = r["bindings"]
    assert b == signature(b["population"], b["table"])
    assert r["layout"] == sha(LAY) and r["bank"] == sha(BANK)
    return r


def optical(binding):
    raw = np.load(corpus.ROOT / "pictures.npy", allow_pickle=False)
    cells = [Glyph.from_image(Image.fromarray(g)) for g in raw]
    assert len(cells) == binding["glyphs"]
    table = Table.restore(references(), cache.PATH.read_bytes(), binding["source"])
    features, unknown = table.lookup(camera(device="cpu"), cells)
    assert features.shape == (len(cells), 384) and torch.isfinite(features).all()
    # Check the low-resolution field against the independent thumbnail kernel.
    original = np.load(corpus.ROOT / "optical.npy", allow_pickle=False)
    assert np.array_equal(np.rint(features[:, 128:].numpy() * 255).astype("u1"), original)
    bank = np.zeros((len(raw) + 1, 384), "<f2")
    bank[1:] = features.numpy()
    assert np.array_equal(bank[1:].astype("f4"), features.numpy())
    np.save(BANK, bank, allow_pickle=False)
    return int(unknown)


def produce(rows, keys, f):
    offset = 0
    for i, r in enumerate(rows, 1):
        q, n = int(r["q"]), int(r["p"])
        assert int(r["start"]) == offset
        values = positions(keys[offset : offset + q + n], q)
        assert values.dtype == np.uint8 and values.shape == (q + n, SIDE)
        f.write(values.tobytes())
        offset += q + n
        if i % 50000 == 0:
            print("arranged", i, offset, flush=True)
    return offset


def main(data, table):
    t = perf_counter()
    root = corpus.src.bounds(8, False)
    if OUT.exists() or LAY.exists() or BANK.exists():
        raise FileExistsError("Keep preceding projection")
    b = signature(data, table)
    unknown = optical(b)
    rows = np.fromfile(corpus.ROOT / "index", corpus.FORMAT)
    assert len(rows) == b["rows"]
    keys = np.memmap(corpus.ROOT / "keys", "<u2", "r")
    plan = np.load(corpus.ROOT / "pairs.npy", allow_pickle=False)
    order = [batches.plan(rows, plan, i) for i in range(2)]
    assert len(order[0]) == len(order[1])
    with LAY.open("xb") as out:
        assert produce(rows, keys, out) == len(keys)
    assert LAY.stat().st_size == len(keys) * SIDE
    record = dict(
        bindings=b,
        bank=sha(BANK),
        layout=sha(LAY),
        cells=len(keys),
        fresh=unknown,
        schedules=[batches.digest(entries) for entries in order],
        updates=len(order[0]),
        slots=sum(len(x.rows) * x.width for x in order[0]),
        max_answers=int(max(rows["count"])),
        cost=corpus.src.receipt(root, t),
    )
    assert not record["cost"]["swap_bytes"]
    write(OUT, record)
    print("geometry", sha(OUT), len(rows), record["updates"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
