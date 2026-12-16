"""Independent reconstruction from the original print atlas, with short final batches."""

from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
import sys

import numpy as np
from safetensors.numpy import load_file
import torch

from equisymbol import spell
from research.glyph_law.spell import compile as maker
from research.stream_legend import sha, read, write

DEST = maker.PUBLIC / "verified.json"


def load(pin):
    if not __debug__ or not pin or sha(maker.RECEIPT) != pin:
        raise ValueError("Need the external table receipt")
    rec = read(maker.RECEIPT)
    assert sha(maker.__file__) == rec["code"]
    assert rec["protocol"] == maker.PROTOCOL == sha(maker.PUBLIC / "protocol.md")
    assert all(sha(k) == v for k, v in rec["bindings"].items())
    assert rec["digests"][maker.TABLE.name] == sha(maker.TABLE) == spell.PINS["spell/readings.bin"]
    return rec


def restricted(logits, candidates):
    # Decompose a Unicode scalar into the three independent ordinary logits.
    def score(name):
        x = ord(name)
        w = x if x < 55296 else x - 2048
        return (
            float(logits[w // 6144]) + float(logits[(w // 64) % 96 + 181]) + float(logits[w % 64 + 277])
        )

    return max(sorted(candidates), key=score)


@torch.no_grad()
def main(pin):
    start = perf_counter()
    cg = maker.data.bounds(8, False)
    if DEST.exists():
        raise FileExistsError(DEST)
    rec = load(pin)
    maker.data.atlas.open_seal(maker.data.BANK)
    ptr = load_file(maker.data.atlas.TABLE)["labels"]
    expected = defaultdict(list)
    for code in np.flatnonzero(ptr >= 0):
        expected[int(ptr[code])].append(chr(code))
    pics = maker.data.pictures().reshape(-1, 16, 16)
    assert len(expected) == len(pics) == 37729
    h = sha256()
    counts = Counter()
    now = perf_counter()
    lookup = spell.Speller()
    restored = perf_counter() - now
    model = maker.projection()

    for offset in range(0, len(pics), 127):
        raster = pics[offset : offset + 127]
        logits = model(raster.float().reshape(-1, 256) / 255.0).double().numpy()
        modes, loss = model.interpret(raster)
        assert torch.isfinite(loss).all()
        letters = maker.scalar.letters(modes.tolist())
        for i, letter in enumerate(letters):
            j = offset + i
            known = expected[j]
            raw = raster[i].numpy().tobytes()
            row = lookup.stamp(raw)
            assert sorted(row.candidates) == known
            assert row.unique == (known[0] if len(known) == 1 else None)
            candidate = restricted(logits[i], known)
            assert row.compatible in known and int(ptr[ord(row.compatible)]) == j
            counts["tiles"] += 1
            counts["names"] += len(known)
            counts["ordinary_changes"] += int(row.learned != letter)
            counts["compatible_changes"] += int(row.compatible != candidate)
            counts["ordinary_outside"] += int(letter not in known)
            counts["collisions"] += int(len(known) > 1)
            h.update(raw)
            h.update((letter + candidate).encode("utf-32le"))
    assert counts["names"] == 37951 and counts["collisions"] == 214
    assert load(pin) == rec
    cost = maker.data.receipt(cg, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        DEST,
        dict(
            code=sha(__file__),
            compiled=pin,
            speller=sha(spell.__file__),
            teachers=sha(maker.data.atlas.TABLE),
            counts=dict(counts),
            restore_seconds=restored,
            cost=cost,
            batch=127,
            verified=h.hexdigest(),
        ),
    )
    print("terminal", sha(DEST), dict(counts), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
