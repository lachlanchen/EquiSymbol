"""Create the independent train/development tables for two-sided contexts."""

from __future__ import annotations
from hashlib import sha256
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import save_file
from radial.stream_actions import Spellings
from radial.stream_raster import Tiles
from radial.stream_spot import Finder, features
from research.stream_spot_data import Encoded, epoch, SEED, EPOCHS, TRAIN
from research.stream_phrase_data import EXTRA, FROZEN, DIR as PREVIOUS
from research.stream_boundary_panel import PUB, HOME, HOLD, inputs, sha, read, write
from research.stream_boundary_contexts import collect
from research.emit_stream_inline import cpu, receipt

DIR = HOME / "data"
DATA = PUB / "data.json"
AUDIT = PUB / "verification.json"
FIT = PUB / "ink.json"
FOLDER = HOME / "ink"
SAMPLE = "944ee1ac05f228a2688cff1c2e4610aad42dabf178672a4a22a2e63fac6f864a"
RULE = "71d743f9dc1cf4f998f4b1f406b249763c9dbeecce090845055b5ccb77b158f9"
CODE = (
    FROZEN
    + EXTRA
    + [
        "research/stream_boundary_contexts.py",
        "research/stream_boundary_data.py",
        "research/stream_boundary_panel.py",
    ]
)


def bound():
    if not __debug__ or sha(PUB / "training.md") != RULE:
        raise ValueError("Training plan")
    inputs(SAMPLE)
    return dict(plan=RULE, panel=SAMPLE, excluded=sha(HOLD), code={f: sha(f) for f in CODE})


def verify(pin):
    if not pin or sha(DATA) != pin:
        raise ValueError("Wrong receipt")
    data = read(DATA)
    assert data["inputs"] == bound()
    for file, x in data["assets"].items():
        assert sha(DIR / file) == x
    return data


def sources():
    v = read(HOLD)
    return set(v["families"]), set(v["queries"]), set(v["unavailable"])


def write_bank(part, name):
    r = np.frombuffer(part.rows, dtype=np.int32).reshape(-1, 5)
    x = np.frombuffer(part.positions, dtype=np.int32)
    targets = np.frombuffer(part.valid, dtype=np.int32).reshape(-1, 2)
    assert len(x) == r[-1, 0] + r[-1, 1] and len(targets) == r[-1, 3] + r[-1, 4]
    np.savez(DIR / (name + ".npz"), cells=x, row=r, valid=targets)
    lengths = []
    for i in range(EPOCHS if name == "fit" else 1):
        idx, shape = epoch(r, SEED + i if name == "fit" else None)
        np.savez(DIR / f"{name}{i}.npz", order=idx, shape=shape)
        lengths.append(len(shape))
    return dict(
        questions=len(r),
        cells=len(x),
        families=len(part.family),
        applications=lengths,
        alternatives=int(r[:, -1].max()),
        categories=part.totals,
        requests=part.seq.hexdigest(),
        longest=int(r[:, 1].max()),
        repeated=int((r[:, -1] > 1).sum()),
    )


def write_tiles(names):
    ids = "".join(names)
    assert all(names[c] == i for i, c in enumerate(ids))
    painter = Spellings(Tiles.load())
    entries = set()
    digest = sha256(b"folio/1")
    converted = []
    for n in range(0, len(ids), 512):
        b = ids[n : n + 512].encode()
        folio = painter.render(b)
        assert painter.bytes(folio) == b
        converted.append(features(folio.cells, "ink").numpy())
        for g in folio.cells:
            entries.add(g.digest)
            digest.update(bytes.fromhex(g.digest))
    ink = np.concatenate(converted, axis=0)
    assert len(entries) == len(ink) == len(ids)
    np.savez(DIR / "palette.npz", ink=ink, chars=np.fromiter(map(ord, ids), np.int32))
    return dict(cells=len(ids), pixels=digest.hexdigest(), aliases=len(ids) - len(set(map(bytes, ink))))


def main():
    t = perf_counter()
    cg = cpu()
    assert not DATA.exists() and not DIR.exists()
    release = bound()
    train = {s: Encoded() for s in TRAIN}
    blocked, questions, absent = sources()
    names, stats = collect(train, blocked, questions, absent)
    assert not train["fit"].family & train["dev"].family
    assert not blocked & (train["fit"].family | train["dev"].family)
    DIR.mkdir()
    table = write_tiles(names)
    schedule = {s: write_bank(part, s) for s, part in train.items()}
    torch.manual_seed(SEED)
    net = Finder()
    weight = "initial.safetensors"
    save_file(net.state_dict(), DIR / weight)
    assert sha(PREVIOUS / weight) == sha(DIR / weight) and bound() == release
    write(
        DATA,
        dict(
            inputs=release,
            params=sum(p.numel() for p in net.parameters()),
            seed=SEED,
            scheduled=schedule,
            **stats,
            palette=table,
            assets={p.name: sha(p) for p in sorted(DIR.iterdir())},
            resources=receipt(cg, t),
        ),
    )
    print("prepared", sha(DATA), schedule["fit"]["questions"], table, flush=True)


if __name__ == "__main__":
    main()
