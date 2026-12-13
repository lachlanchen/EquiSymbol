"""Order and cue interventions over training names, ink, and English headwords."""

from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from random import Random
import sys
import time

import numpy as np
from PIL import Image
from radial.stream_actions import Spellings
from radial.stream_folio import Glyph
from radial.stream_raster import Tiles
from radial.stream_spot import ink, code, LIMIT, WIDTH
from research.stream_referent_books import (
    restore,
    entries,
    excluded,
    read,
    write,
    receipt,
    cpu,
    sha,
    reader,
    ACCEPT,
    SEED,
    DEST,
    TRAIN,
    PUB,
    HOME,
    Encoded,
    save,
    h,
)
from research.stream_referent_frames import direct, roles as prompts
from research.stream_transfer_books import fill, COUNTS
from research.stream_referents import previous, SOURCE

EXTRA = PUB / "interventions.json"
DATA = HOME / "interventions"
BANKS = ("han", "latin", "ink")
BLOCKS = {"fit": 131072, "dev": 4096}
TEACH = 32768
DIRECT = 262144
SEED_ORDER = SEED + 1
EPOCHS = 3


def links(pin):
    return dict(
        books=pin,
        files={
            k: sha(k)
            for k in [
                "research/stream_referent_pairs.py",
                "research/stream_referent_frames.py",
                "research/stream_spot_data.py",
                "radial/stream_spot.py",
                "radial/stream_actions.py",
                "radial/stream_raster.py",
            ]
        },
    )


def extend(rng, vocab, roles, names, withheld):
    table = Encoded()
    bank = defaultdict(list)
    for item in read(ACCEPT):
        bank[tuple(item["index"][:2])].append(item["frame"])
    for task, weight in enumerate(COUNTS):
        for j in range(weight * TEACH):
            z = j % 2
            role = "han" if task == 0 else "latin" if task == 1 else "all"
            if task >= 4:
                role = ("han", "latin")[(j // 2) % 2]
            pool = roles["fit", role]
            for attempt in range(500):
                x, g, _ = vocab[rng.choice(pool)]
                y = ""
                if task >= 4:
                    y, v, _ = vocab[rng.choice(pool)]
                    if v == g or x == y:
                        continue
                q = fill(rng.choice(bank[z, task]), z, task, x, y, rng.random() < 0.75)
                if table.push(g, q, "", x, "teacher", str(task), z, names, withheld):
                    break
            else:
                raise RuntimeError("admission")
        print("teacher", task, len(table.rows) // 5, flush=True)
    for j in range(DIRECT):
        z = int(j % 4 != 0)
        for attempt in range(500):
            x, g, _ = vocab[rng.choice(roles["fit", "han"])]
            q = direct(rng, z, x)
            if table.push(g, q, "", x, "adjacent", "direct", z, names, withheld):
                break
        else:
            raise RuntimeError("admission")
    assert len(table.rows) // 5 == sum(COUNTS) * TEACH + DIRECT
    return table


def reserved():
    _, _, _, seen = previous.rejects()
    for row in read(previous.PANEL)["art"]:
        seen.update(row["targets"])
        if row["source"]:
            seen.add(row["source"])
    seen.update(p["digest"] for p in read(SOURCE)["pictures"])
    return seen


def fetch(lib, item):
    with Image.open(BytesIO(lib.picture(item))) as pic:
        return Glyph.from_image(pic)


class Drawings:
    """The image branch has no access to a title code in the input at any position."""

    def __init__(self, lib, seen):
        self.lib = lib
        self.forbidden = set(seen)
        self.pics = {}
        self.skip = set()
        self.used = defaultdict(set)

    def get(self, side, item):
        key = item["sha"]
        if key in self.skip:
            return None
        if key not in self.pics:
            g = fetch(self.lib, item)
            if g.digest in self.forbidden:
                self.skip.add(key)
                return None
            self.pics[key] = dict(
                sha=key, size=item["size"], offset=item["offset"], digest=g.digest, split=side
            )
        if self.pics[key]["split"] != side:
            return None
        self.used[side].add(self.pics[key]["digest"])
        return ("pic", key)


def opposite(rng):
    # Use independent draws per order. Do not change the displayed order or the language.
    return [2 * k + rng.randrange(2) for k in (0, 1) for _ in (0, 1)]


def four(a, b, c, one, two):
    out = []
    for x, y in ((one, two), (two, one)):
        prefix = list(a) + list(x) + list(b) + list(y)
        starts = (len(a), len(prefix) - len(y))
        choices = [(s, s + len(t) - 1) for s, t in zip(starts, (x, y), strict=True)]
        for r in (0, 1):
            out.append((prefix + list(c[r]), choices[r], choices[1 - r]))
    return out


def blocks(side, count, rng, vocab, roles, names, withheld, art):
    positions = array("i")
    labels = np.empty((count * 4, 2, 2), dtype=np.int32)
    rows = np.empty((count * 4, 5), dtype=np.int32)
    choices = np.empty((count, 4), dtype=np.int8)
    pairs = np.empty((count, 4), dtype=np.int32)
    tally = Counter()
    passages = sha256()
    for k in range(count):
        z = k % 2
        kind = k // 2 % 3
        role = BANKS[kind]
        pool = roles[side, role]
        for attempt in range(500):
            u, v = rng.sample(pool, 2)
            left, right = vocab[u], vocab[v]
            if left[1] == right[1] or left[0] == right[0]:
                continue
            if role == "ink":
                cards = [[p for p in row[2] if p["c"] == row[0]] for row in (left, right)]
                if not all(cards):
                    continue
                artwork = [art.get(side, rng.choice(items)) for items in cards]
                if None in artwork or artwork[0] == artwork[1]:
                    continue
                x, y = ([p] for p in artwork)
            else:
                x, y = left[0], right[0]
            a, b, c = prompts(rng, z)
            views = four(a, b, c, x, y)
            if any(
                len(seq) > LIMIT
                or h("".join(w if isinstance(w, str) else "\ufffc" for w in seq)) in withheld
                for seq, _, _ in views
            ):
                tally["filtered"] += 1
                continue
            break
        else:
            raise RuntimeError(("admission", side, k, role))
        choices[k] = opposite(rng) if side == "fit" else [0, 1, 2, 3]
        pairs[k] = u, v, kind, z
        tally[role] += 1
        tally["en" if not z else "zh"] += 1
        for i, (seq, yes, no) in enumerate(views):
            n = 4 * k + i
            rows[n] = len(positions), len(seq), len(seq), n, 1
            positions.extend(names.setdefault(c, len(names)) for c in seq)
            assert 0 <= yes[0] <= yes[1] < len(seq) and yes[1] - yes[0] < WIDTH
            labels[n] = yes, no
            passages.update(repr(seq).encode() + b"\n")
    f = DATA / (side + ".npz")
    np.savez(
        f,
        cells=np.frombuffer(positions, dtype=np.int32),
        row=rows,
        valid=labels[:, 0],
        other=labels[:, 1],
        choices=choices,
        pairs=pairs,
    )
    return dict(
        blocks=count,
        rows=len(rows),
        stats=tally,
        positions=len(positions),
        max_length=int(rows[:, 1].max()),
        views=passages.hexdigest(),
        duplicate_role_pairs=int(np.sum(choices[:, ::2] == choices[:, 1::2])),
        left=int(np.sum(choices % 2 == 0)),
        families=len({vocab[i][1] for i in pairs[:, :2].flat}),
        pictures=len(art.used[side]),
    )


def palette(names, art):
    print("inputs", len(names), flush=True)
    painter = Spellings(Tiles.load())
    index = []
    unique = set()
    matrix = np.empty((len(names), 512), dtype=np.float32)
    for n, (c, i) in enumerate(names.items()):
        assert i == n
        if isinstance(c, str):
            tile = painter.cell(c)
            index.append(c)
        else:
            item = art.pics[c[1]]
            tile = fetch(art.lib, item)
            assert item["digest"] == tile.digest
            index.append(item)
        matrix[i, :256] = ink(tile)
        matrix[i, 256:] = code(tile)
        unique.add(tile.digest)
    np.save(DATA / "plane.npy", matrix)
    write(DATA / "map.json", index)
    return dict(
        inputs=len(names),
        drawings=sum(isinstance(c, dict) for c in index),
        unique=len(unique),
        distinct_codes=int(len(np.unique(matrix[:, 256:], axis=0))),
        raw=int(matrix.nbytes),
    )


def schedule(base, counts, seed):
    # Preserve all four rows of a reference block and give both arms the same padded shape.
    stack = []
    common = len(base)
    rng = np.random.Generator(np.random.PCG64(seed)) if seed is not None else None
    for part, lens in enumerate((base, counts.max(axis=1))):
        size = (lens + 7) // 8 * 8
        block = 4 if part else 1
        for n in np.unique(size):
            top = min(256, 16384 // int(n)) // block
            ix = np.flatnonzero(size == n).astype("int32")
            if rng is not None:
                rng.shuffle(ix)
            for i in range(0, len(ix), top):
                sub = ix[i : i + top]
                rows = (
                    sub
                    if not part
                    else (common + sub[:, None] * 4 + np.arange(4, dtype="int32")).ravel()
                )
                stack.append((int(n), part, rows))
    if rng is not None:
        rng.shuffle(stack)
    shape = np.array([(n, 0, len(rows), part) for n, part, rows in stack], dtype=np.int32)
    shape[1:, 1] = np.cumsum(shape[:-1, 2])
    order = np.concatenate([rows for n, part, rows in stack])
    assert len(order) == common + counts.size and max(shape[:, 0] * shape[:, 2]) <= 16384
    return shape, order


def schedules(side):
    q = [np.load(DEST / f"{side}.npz")["row"][:, 1].copy()]
    if side == "fit":
        q.append(np.load(DEST / "supplement.npz")["row"][:, 1].copy())
    base = np.concatenate(q)
    blocks = np.load(DATA / (side + ".npz"))["row"][:, 1].reshape(-1, 4)
    stats = []
    for e in range(EPOCHS if side == "fit" else 1):
        shape, order = schedule(base, blocks, SEED_ORDER + e if side == "fit" else None)
        np.savez(DATA / f"{side}{e}.npz", shape=shape, order=order)
        stats.append(
            dict(
                rows=len(order),
                steps=len(shape),
                role_steps=int(shape[:, -1].sum()),
                padded=int(shape[:, 0].astype(np.int64) @ shape[:, 2]),
            )
        )
    return stats


def check(pin, deep=True):
    assert __debug__ and pin and sha(EXTRA) == pin
    r = read(EXTRA)
    assert links(r["binding"]["books"]) == r["binding"]
    if deep:
        restore(r["binding"]["books"])
        assert sha(DEST / "supplement.npz") == r["extra"]["sha256"]
        assert all(sha(DATA / file) == value for file, value in r["artifacts"].items())
    return r


def main(pin):
    now = time.perf_counter()
    cgroup = cpu()
    assert not DATA.exists() and not EXTRA.exists() and not (DEST / "supplement.npz").exists()
    _, names = restore(pin)
    bound = links(pin)
    locked = excluded()
    vocab, roles = entries(locked)
    loaded = sha256("\n".join(repr(x[:2]) for x in vocab).encode()).hexdigest()
    rng = Random(SEED)
    extension = extend(rng, vocab, roles, names, locked[1])
    extra = save(extension, "supplement")
    del extension
    DATA.mkdir()
    with reader() as lib:
        art = Drawings(lib, reserved())
        subjects = {s: blocks(s, BLOCKS[s], rng, vocab, roles, names, locked[1], art) for s in TRAIN}
        assert not art.used["fit"].intersection(art.used["dev"])
        info = palette(names, art)
    buckets = {s: schedules(s) for s in TRAIN}
    assert bound == links(pin)
    write(
        EXTRA,
        dict(
            binding=bound,
            extra=extra,
            blocks=subjects,
            schedule=buckets,
            plane=info,
            banned=len(art.forbidden),
            vocabulary=loaded,
            rejected_drawings=len(art.skip),
            artifacts={p.name: sha(p) for p in DATA.iterdir()},
            cost=receipt(cgroup, now),
        ),
    )
    print(sha(EXTRA), subjects, buckets, info, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
