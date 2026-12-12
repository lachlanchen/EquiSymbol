"""Paired visual exposures from OBIMD. Release addresses and draws exclude text labels."""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from hashlib import sha256
import gzip
import time

import numpy as np
import orjson

from research.vision_paths import ilm_root
from research.stream_legend import ROOT, EVIDENCE, read, write, sha
from research.emit_stream_inline import cpu, receipt

PROJECT = ilm_root()
ORIGIN = PROJECT / "references/evidence/oracle_account_data"
STORE = PROJECT / "artifacts/oracle_account_data"
PUBLIC = EVIDENCE / "tracing"
LOCAL = ROOT / "tracing"
CARD = PUBLIC / "sources.json"
PARENT = "df50499c1340fa139cd1c91455e06ca368963a0cf8d232071b3582e8f3f0896e"
PLAN = "c7f2f33320789ea98b536306618ea722a4c7ecb59791bea98d22e7618132fb20"
VIEWS = ("rubbing", "facsimile")
SPLITS = ("train", "dev", "heji", "huadong")


def verify(path, pin):
    if not pin or sha(path) != pin:
        raise ValueError("Different source: " + str(path))
    return read(path)


def hash64(tile):
    if tile.shape != (64, 64) or tile.dtype != np.uint8:
        raise ValueError("Unknown pixels")
    return sha256(tile.tobytes()).hexdigest()


def inventory():
    return verify(ORIGIN / "preparation.json", PARENT)


def arrays(views=VIEWS):
    required = inventory()["physical"]
    out = {}
    for view in views:
        path = STORE / (view + ".npy")
        if sha(path) != required[view]:
            raise ValueError("Changed image bank")
        out[view] = np.load(path, mmap_mode="r", allow_pickle=False)
    return out


def inputs(split):
    file = "fit.jsonl.gz" if split == "fit" else split + ".sources.jsonl.gz"
    path = ORIGIN / file
    if sha(path) != inventory()["files"][file]:
        raise ValueError("Wrong view manifest")
    with gzip.open(path) as f:
        for line in f:
            row = orjson.loads(line)
            assert row["split"] == split
            yield row["piece"], row["group"], row["start"], row["cells"]


@dataclass(frozen=True)
class Pair:
    piece: str
    group: int
    position: int
    index: int
    rubbing: str
    facsimile: str


def target(piece):
    k = int(sha256(("tracing/1/" + piece).encode()).hexdigest()[:8], 16)
    return "train" if k % 20 else "dev"


def split_fit(rows):
    held = {v: {getattr(p, v) for k in SPLITS[1:] for p in rows[k]} for v in VIEWS}
    train = []
    stats = Counter()
    for p in rows["train"]:
        collision = tuple(v for v in VIEWS if getattr(p, v) in held[v])
        if collision:
            stats["+".join(collision)] += 1
        else:
            train.append(p)
    return dict(rows, train=train), dict(stats)


def intersect(rows):
    indices = {}
    for k in SPLITS:
        assert len({p.index for p in rows[k]}) == len(rows[k])
        indices[k] = {name: {getattr(p, name) for p in rows[k]} for name in (*VIEWS, "piece")}
    result = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            z = {v: len(indices[a][v] & indices[b][v]) for v in indices[a]}
            assert not z["piece"] and (a != "train" or not any(z.values()))
            result[a + "-" + b] = z
    return result


def path(split):
    if split not in SPLITS:
        raise ValueError("Bad roster")
    return LOCAL / (split + ".jsonl.gz")


def store(split, pairs):
    p = path(split)
    raw = b"".join(orjson.dumps(asdict(r)) + b"\n" for r in pairs)
    p.write_bytes(gzip.compress(raw, compresslevel=4, mtime=0))
    return dict(
        pairs=len(pairs),
        pieces=len({r.piece for r in pairs}),
        groups=len({(r.piece, r.group) for r in pairs}),
        rubbings=len({r.rubbing for r in pairs}),
        targets=len({r.facsimile for r in pairs}),
        sha256=sha(p),
    )


def panel(pin, split):
    meta = verify(CARD, pin)
    if (
        not meta["ready"]
        or meta["plan"] != PLAN
        or meta["prior"] != PARENT
        or sha(PUBLIC / "plan.md") != PLAN
        or sha(__file__) != meta["implementation"]
    ):
        raise ValueError("Unidentified training and evaluation data")
    s = meta["rosters"][split]
    p = path(split)
    if sha(p) != s["sha256"]:
        raise ValueError("Incomplete or changed split")
    with gzip.open(p) as f:
        order = [Pair(**orjson.loads(r)) for r in f]
    if not len(order) == s["pairs"]:
        raise ValueError("Missing positions")
    return order


def take(bank, pairs, view):
    result = np.asarray(bank[[x.index for x in pairs]])
    for im, row in zip(result, pairs, strict=True):
        if hash64(im) != getattr(row, view):
            raise ValueError("Different physical address")
    return result


def partition(pairs):
    d = defaultdict(list)
    for i, r in enumerate(pairs):
        d[r.piece].append(i)
    return [np.array(ix, dtype=np.int64) for ix in d.values()]


def exchange(pairs):
    order = partition(pairs)
    if len(order) < 2:
        raise ValueError("No valid donor")
    result = np.empty(len(pairs), np.int64)
    for a, b in zip(order, order[1:] + order[:1], strict=True):
        result[a] = np.resize(b, len(a))
    assert all(pairs[i].piece != pairs[j].piece for i, j in enumerate(result))
    return result


def main():
    start = time.perf_counter()
    c = cpu()
    if CARD.exists() or sha(PUBLIC / "plan.md") != PLAN:
        raise ValueError("Preparation locked")
    LOCAL.mkdir(exist_ok=True, parents=True)
    bank = arrays()
    rows = {k: [] for k in SPLITS}
    seen = set()
    missing = {}
    for split in ("fit", "heji", "huadong"):
        stats = Counter()
        for name, group, startpos, cells in inputs(split):
            k = target(name) if split == "fit" else split
            for j, item in enumerate(cells):
                index = startpos + j
                assert index not in seen
                seen.add(index)
                for v in VIEWS:
                    raw = bank[v][index]
                    if item[v] is not None:
                        assert hash64(raw) == item[v] and np.ptp(raw) > 0
                        if v == "facsimile":
                            assert np.logical_or(raw == 255, raw == 0).all()
                    else:
                        assert raw.min() == 255
                if not all(item[v] for v in VIEWS):
                    stats["+".join(v for v in VIEWS if not item[v])] += 1
                    continue
                rows[k].append(Pair(name, group, j, index, *[item[v] for v in VIEWS]))
        missing[split] = dict(stats)
    assert len(seen) == sum(i["cells"] for i in inventory()["counts"].values())
    rows, removed = split_fit(rows)
    overlaps = intersect(rows)
    rosters = {k: store(k, r) for k, r in rows.items()}
    for r in rows.values():
        exchange(r)
    ready = all(len(rows[k]) >= (40000 if k == "train" else 1000) for k in SPLITS)
    write(
        CARD,
        dict(
            ready=ready,
            plan=PLAN,
            prior=PARENT,
            implementation=sha(__file__),
            rows=len(seen),
            missing=missing,
            removed=removed,
            rosters=rosters,
            intersections=overlaps,
            resources=receipt(c, start),
        ),
    )
    print(
        sha(CARD), ready, removed, overlaps, {k: (r["pairs"], r["pieces"]) for k, r in rosters.items()}
    )


if __name__ == "__main__":
    main()
