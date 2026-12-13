"""Independent output directory for the varied-language study."""

from __future__ import annotations
import hashlib
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file
from radial.stream_actions import Spellings
from radial.stream_raster import Tiles
from radial.stream_spot import Finder, features
from research.stream_spot_data import Encoded, epoch, SEED, EPOCHS, FROZEN, TRAIN, DIR as FIRST
from research.stream_phrase_panel import sha, read, write, verify as cohort, PUB, HOME, BLOCK
from research.stream_phrase_requests import collect
from research.emit_stream_inline import cpu, receipt

DATA = PUB / "data.json"
DIR = HOME / "data"
PLAN = PUB / "training.md"
SAMPLE = "693e1acd479fd8eecc1b3ba2632d39d01bc16980b7b8bec5b20107073e720e54"
RULE = "e800d6e50d7f4a229661d4e19db0ba8244f165b1bfc0467b9345f331c901bc06"
BASE = "research/stream_phrase_requests.py"
EXTRA = [
    BASE,
    "research/stream_phrase_data.py",
    "research/stream_turns.py",
    "radial/stream_dialogue.py",
    "radial/stream_codec.py",
    "models/glyph-stream/bytes.json",
    "evidence/stream-v1/chat/conversation.json",
    "evidence/stream-v1/chat/curated.json",
    "evidence/stream-v1/shelf/fit.json",
    "research/train_stream_spot.py",
    "research/stream_phrase_panel.py",
]


def checkpins():
    assert __debug__ and sha(PLAN) == RULE
    cohort(SAMPLE)
    return dict(
        panel=SAMPLE,
        plan=RULE,
        blocked=sha(BLOCK),
        files={str(path): sha(path) for path in FROZEN + EXTRA},
    )


def sources():
    bl = read(BLOCK)
    return set(bl["families"]), set(bl["queries"])


def save(x, split):
    row = np.asarray(x.rows, dtype=np.int32).reshape(-1, 5)
    valid = np.asarray(x.valid, dtype=np.int32).reshape(-1, 2)
    cells = np.asarray(x.positions, dtype=np.int32)
    assert row[-1, 0] + row[-1, 1] == len(cells)
    np.savez(DIR / (split + ".npz"), row=row, valid=valid, cells=cells)
    counts = []
    for e in range(EPOCHS if split == "fit" else 1):
        order, shape = epoch(row, SEED + e if split == "fit" else None)
        np.savez(DIR / f"{split}{e}.npz", order=order, shape=shape)
        counts.append(len(shape))
    return dict(
        questions=len(row),
        families=len(x.family),
        cells=len(cells),
        repeated=int((row[:, -1] > 1).sum()),
        longest=int(row[:, 1].max()),
        alternatives=int(row[:, -1].max()),
        categories=x.totals,
        applications=counts,
        requests=x.seq.hexdigest(),
    )


def palette(alphabet):
    painter = Spellings(Tiles.load())
    stream = "".join(alphabet)
    keys = []
    pieces = []
    for i in range(0, len(stream), 512):
        raw = stream[i : i + 512].encode()
        cells = painter.render(raw)
        assert painter.bytes(cells) == raw
        keys.extend(g.digest for g in cells.cells)
        pieces.append(features(cells.cells, "ink").numpy())
    pixels = np.concatenate(pieces)
    assert len(set(keys)) == len(stream) == len(pixels)
    np.savez(DIR / "palette.npz", ink=pixels, chars=np.array(list(map(ord, stream)), np.int32))
    return dict(
        cells=len(keys),
        aliases=len(keys) - len(set(map(bytes, pixels))),
        pixels=hashlib.sha256(b"folio/1" + bytes.fromhex("".join(keys))).hexdigest(),
    )


def verify(pin):
    if not pin or sha(DATA) != pin:
        raise ValueError("Missing data receipt")
    d = read(DATA)
    assert d["inputs"] == checkpins()
    for k, p in d["assets"].items():
        if sha(DIR / k) != p:
            raise ValueError("Corrupt asset " + k)
    return d


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    assert pin == SAMPLE and not DATA.exists()
    checks = checkpins()
    parts = {k: Encoded() for k in TRAIN}
    blocked, held = sources()
    letters, stats = collect(parts, blocked, held)
    assert not parts["fit"].family & parts["dev"].family and not blocked & set.union(
        *(x.family for x in parts.values())
    )
    DIR.mkdir(exist_ok=False)
    chart = palette(letters)
    scheduled = {k: save(v, k) for k, v in parts.items()}
    torch.manual_seed(SEED)
    net = Finder()
    weight = DIR / "initial.safetensors"
    save_file(net.state_dict(), weight)
    assert sha(weight) == sha(FIRST / weight.name) and checks == checkpins()
    write(
        DATA,
        dict(
            inputs=checks,
            seed=SEED,
            params=sum(p.numel() for p in net.parameters()),
            scheduled=scheduled,
            palette=chart,
            **stats,
            assets={p.name: sha(p) for p in sorted(DIR.iterdir())},
            resources=receipt(cg, start),
        ),
    )
    print("prepared", sha(DATA), scheduled["fit"]["questions"], chart)


if __name__ == "__main__":
    main(sys.argv[1])
