"""Prepare only training recordings and candidate addresses. No challenge cases."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from radial.stream_atlas import normalize
from radial.stream_brush import tile
from research import stream_tablets as clay
from research import stream_writing_draws as brush
from research.stream_unlisted_alphabets import (
    kit,
    OLD,
    CLAY,
    PUB,
    LOCAL,
    sha,
    read,
    write,
    PLAN,
    cpu,
    receipt,
)

STEPS = 8192
BS = 128
WIDTH = 16
SEED = 841102
DESIGN = PUB / "plan.md"
READY = PUB / "training.json"
BANK = LOCAL / "fit.u8"
ROSTER = LOCAL / "groups.json"
DRAWS = LOCAL / "queries.npy"
KIND = ("background", "clay", "history", "modern")


def cameras(image, plane=None):
    if plane is None:
        plane = tile(image)
    if plane is None or not np.any(plane):
        return None
    gray = np.asarray(image.convert("L")) if image is not None else 255 - plane
    a = normalize(gray)
    if not a.any():
        return None
    return np.stack((a, plane))


def prepare(pin, rng):
    data = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    bytes_per = 2 * 48 * 48
    cursor = 0
    with BANK.open("xb") as body:

        def bank(source, items):
            nonlocal cursor
            seen = defaultdict(dict)
            for label, image, array in items:
                counts[source]["supplied"] += 1
                field = cameras(image, array)
                if field is None:
                    counts[source]["blank"] += 1
                    continue
                assert field.dtype == np.uint8 and field.nbytes == bytes_per
                address = sha256(field).digest()
                if address in seen[label]:
                    counts[source]["same_pair_of_views"] += 1
                    continue
                seen[label][address] = True
                body.write(field)
                data[source][str(label)].append(cursor)
                cursor += 1
            counts[source].update(
                labels=len(data[source]),
                repeatable=sum(len(v) > 1 for v in data[source].values()),
                usable=len([v for r in data[source].values() for v in r]),
            )
            print(source, dict(counts[source]), flush=True)

        from itertools import groupby

        for name, letters in groupby(kit.background(OLD, "fit"), lambda row: row[0]):
            bank(
                "alphabet/" + name,
                (
                    (label, Image.fromarray(im), None)
                    for _, label, recordings in letters
                    for im in recordings
                ),
            )
        assert len(data) == 25
        bank(
            "clay",
            (
                (obj["label"], im.crop(tuple(obj["box"])), None)
                for _, im, meta in clay.training("fit", CLAY)
                for obj in meta["boxes"]
            ),
        )
        ink, labels, _, _ = brush.inventory(pin)
        n = brush.NUMBER
        assert n == 249524 and len(labels) == 606185
        for source, lo, hi in (("history", 0, n), ("modern", n, len(labels))):
            selection = lo + rng.permutation(hi - lo)[:65536]
            bank(source, ((int(labels[i]), None, ink[i]) for i in selection))
    assert BANK.stat().st_size == cursor * bytes_per
    return {name: list(d.values()) for name, d in data.items()}, dict(counts), cursor


def problem(rng, labels, n):
    """Sample n independent queries and K distinct keys, without a label as input."""
    sizes = np.fromiter(map(len, labels), dtype=np.int32)
    repeated = np.flatnonzero(sizes >= 2)
    if len(repeated) == 0 or len(sizes) < 2:
        raise ValueError("Too few recurring labels")
    # Every label contains distinct two-camera recordings at construction.
    flat = np.asarray([i for rows in labels for i in rows], dtype=np.int32)
    start = sizes.cumsum() - sizes
    k = min(WIDTH, len(sizes) - 1)
    tag = rng.integers(0, 8, n)
    repeated_image = tag == 5
    omitted = tag >= 6
    q = rng.choice(repeated, n)
    qrecord = rng.integers(sizes[q])
    match = (qrecord + rng.integers(1, sizes[q])) % sizes[q]
    match[repeated_image] = qrecord[repeated_image]
    # Draw without replacement by sampling from the remaining ranks.
    # Ordered unused ranks are obtained by skipping earlier choices.
    choices = np.empty((n, k), dtype=np.int32)
    for col in range(k):
        value = rng.integers(len(labels) - 1 - col, size=n, dtype=np.int32)
        for previous in np.sort(choices[:, :col], axis=1).T:
            value += value >= previous
        choices[:, col] = value
    choices += choices >= q[:, None]
    pos = rng.integers(k, size=n)
    answer = flat[start[q] + match]
    raw = flat[start[choices] + rng.integers(sizes[choices])]
    have = np.flatnonzero(~omitted)
    raw[have, pos[have]] = answer[have]
    draws = np.full((n, WIDTH + 2), -1, dtype=np.int32)
    draws[:, 0] = flat[start[q] + qrecord]
    draws[:, 1 : k + 1] = raw
    draws[:, -1] = np.where(omitted, WIDTH, pos)
    assert np.array_equal((draws[:, 0, None] == raw).any(axis=1), repeated_image)
    return draws, dict(
        related=int((tag < 5).sum()),
        identical=int(repeated_image.sum()),
        null=int(omitted.sum()),
        keys=k,
    )


def draw(groups, rng):
    languages = sorted(k for k in groups if k.startswith("alphabet/"))
    blocks = defaultdict(list)
    for step in range(STEPS):
        bank = KIND[step % 4]
        source = languages[rng.integers(len(languages))] if bank == KIND[0] else bank
        blocks[source].append(step)
    array = np.empty((STEPS, BS, WIDTH + 2), np.int32)
    audit = {}
    for s, rows in blocks.items():
        slab, audit[s] = problem(rng, groups[s], BS * len(rows))
        array[rows] = slab.reshape(len(rows), BS, WIDTH + 2)
    return array, audit


def verified(pin):
    if sha(READY) != pin:
        raise ValueError("Different training manifest")
    r = read(READY)
    for f, s in r["files"].items():
        if sha(f) != s:
            raise ValueError(f"Mismatch on {f}")
    return r


def main(plan, design, inventory):
    root = cpu()
    start = time.perf_counter()
    assert sha(PLAN) == plan and sha(DESIGN) == design
    assert not READY.exists() and not BANK.exists() and not DRAWS.exists()
    rng = np.random.default_rng(SEED)
    groups, counts, cursor = prepare(inventory, rng)
    write(ROSTER, groups)
    draws, episodes = draw(groups, rng)
    assert (draws[:, :, :-1] < cursor).all()
    np.save(DRAWS, draws, allow_pickle=False)
    files = [
        BANK,
        ROSTER,
        DRAWS,
        PLAN,
        DESIGN,
        Path(__file__).relative_to(Path.cwd()),
        "research/stream_writing_draws.py",
        "research/stream_unlisted_alphabets.py",
        "research/stream_tablets.py",
        "research/stream_alphabets.py",
        "radial/stream_atlas.py",
        "radial/stream_brush.py",
    ]
    write(
        READY,
        dict(
            seed=SEED,
            inscriptions=inventory,
            background=OLD,
            clay=CLAY,
            steps=STEPS,
            batch=BS,
            drawings=cursor,
            counts=counts,
            queries=episodes,
            files={str(f): sha(f) for f in files},
            resources=receipt(root, start),
        ),
    )
    print(sha(READY), cursor)


if __name__ == "__main__":
    main(*sys.argv[1:])
