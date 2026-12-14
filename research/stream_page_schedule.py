"""A single auditable draw from all collections for one- or two-board learning."""

from __future__ import annotations
import hashlib
import math
import numpy as np

from research.prepare_stream_pages import GROUPS, WINDOW
from research.stream_visual_pretraining import SEED

BATCH = 128
LOW = 26
PINNED = ("library", "early-books")
# Relative weight per eligible page while drawing from the remainder.
WEIGHTS = {
    "wikipedia-zh": 2.0,
    "csg": 1.8,
    "more-csg": 1.8,
    "minimind": 1.5,
    "stories": 0.58,
    "wikipedia-en": 1.25,
    "more-wiki": 1.25,
    "textbooks": 1.18,
}
INCREMENT = 256
PLAN = 9 * 3600
PROBES = 64


def steps(n, rate):
    """Constrain both the measured cost and the number of covered positions."""
    if not (0 < rate < float("inf")):
        raise ValueError("Measure steady updates")
    return int(min(math.floor(PLAN / rate), n * 7 // (BATCH * 6)) // INCREMENT * INCREMENT)


def quota(keys, capacity, want):
    """Integer proportional allocation with upper bounds and largest remainders."""
    if not 0 <= want <= sum(capacity):
        raise ValueError("Invalid allocation")
    q = [0] * len(keys)
    while sum(q) < want:
        need = want - sum(q)
        w = [(c - a) * WEIGHTS.get(k, 1.0) for k, c, a in zip(keys, capacity, q, strict=True)]
        exact = [need * x / sum(w) for x in w]
        added = [min(c - a, int(n)) for c, a, n in zip(capacity, q, exact, strict=True)]
        q = [a + b for a, b in zip(q, added, strict=True)]
        ranked = sorted(range(len(w)), key=lambda i: (-(exact[i] - added[i]), i))
        for i in ranked:
            if q[i] < capacity[i] and sum(q) < want:
                q[i] += 1
    return q


def amounts(sizes, requested):
    n = sum(sizes.values())
    used = {k: sizes[k] for k in PINNED}
    if requested < n:
        names = [k for k in sizes if k not in PINNED]
        used.update(
            zip(
                names,
                quota(names, [sizes[k] for k in names], requested - sum(used.values())),
                strict=True,
            )
        )
    else:
        extra = requested - n
        if extra > n // 6:
            raise ValueError("Beyond review budget")
        used = sizes.copy()
        for k in PINNED:
            add = min(extra, sizes[k])
            used[k] += add
            extra -= add
        # Additional positions are distinct within the focused review.
        rest = [
            k for k in ("wikipedia-zh", "csg", "more-csg", "wikipedia-en", "more-wiki") if k in sizes
        ]
        for k, v in zip(rest, quota(rest, [sizes[k] for k in rest], extra), strict=True):
            used[k] += v
    if sum(used.values()) != requested or min(used.values()) < 1:
        raise ValueError("Insufficient time to cover all corpora")
    return used


def digest(numbers):
    return hashlib.sha256(memoryview(numbers).cast("B")).hexdigest()


def sizes(info, part):
    return {g: int(info[part]["groups"][g]["pages"]) for g in GROUPS}


def shuffled(info, count):
    """Unpack the sealed page order only for the active optimizer batch."""
    lengths = sizes(info, "fit")
    allocation = amounts(lengths, count * BATCH)
    rng = np.random.Generator(np.random.PCG64(SEED + 16))
    blocks = []
    spec = {}
    if len(GROUPS) > (1 << (32 - LOW)):
        raise ValueError("Too many collections")
    for i, (k, n) in enumerate(lengths.items()):
        if n > 1 << LOW:
            raise ValueError("Page address overflow")
        use = allocation[k]
        spec[k] = dict(available=n, unique=min(n, use), repeated=max(0, use - n), windows=use)
        tag = np.uint32(i << LOW)
        if use >= n:
            blocks.append(np.arange(n, dtype="<u4") | tag)
            use -= n
        if use:
            p = rng.choice(n, use, replace=False).astype("<u4")
            blocks.append(p | tag)
    order = np.concatenate(blocks)
    rng.shuffle(order)
    return order.reshape(count, BATCH), dict(
        steps=count,
        seed=SEED + 16,
        bytes_sha256=digest(order),
        slots=count * BATCH * WINDOW,
        groups=spec,
    )


def unpack(numbers):
    t = numbers.astype(np.uint64)
    return np.stack((t >> LOW, t % np.uint64(1 << LOW)), -1)


def validation(info):
    """Uniform draws per collection, with deterministic balancing at the boundary."""
    rng = np.random.Generator(np.random.PCG64(SEED + 17))
    keys = []
    for i, (k, n) in enumerate(sizes(info, "dev").items()):
        if n < 1:
            raise ValueError("Missing dev material " + k)
        take = min(PROBES, n)
        p = rng.choice(n, take, replace=False)
        keys.append(np.stack((np.full_like(p, i), p), 1).astype("<u8"))
    return keys, dict(
        seed=SEED + 17,
        bytes_sha256=digest(np.concatenate(keys)),
        windows=dict(zip(GROUPS, map(len, keys), strict=True)),
    )
