"""A single registered order and two presentations for all three reader arms."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
from hashlib import sha256
import sys
import numpy as np
from radial.stream_attention_transfer import positions
from research import reserve_stream_swaps as src
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

SCRIPT = "research/prepare_stream_swaps.py"
STORE = src.PRIVATE / "compiled"
REPORT = src.PUBLIC / "schedule.json"
FILES = ("bank.npy", "lessons.npy", "cells", "layout", "menu.npy")
MODES = ("whole", "initial", "single", "outside")
STEPS = 8192
SEED = 261226
BIND = (SCRIPT, "radial/stream_attention_transfer.py", "radial/stream_pointer_vision.py")


def cycles(n, rng, length):
    return np.concatenate([rng.permutation(n) for _ in range((length + n - 1) // n)])[:length]


def recover(raw, k, offset):
    table, ids, labels = raw
    row = table[k]
    start, q, p = map(int, (row["keys"], row["question"], row["page"]))
    x = (ids[start : start + q + p].astype("i4") + offset).tolist()
    assert row["count"] == 1 and min(x) > offset
    i, n = divmod(int(labels[int(row["start"])]), 96)
    return x[:q], x[q:], i, n + 1


def views(page, i, n, j, m, kind, a, b, blank, rng):
    """Pages AB and BA, each followed by the two answer addresses."""
    if min(i, j) < 0 or max(i + n, j + m) > len(page) or min(n, m) < 1 or max(i, j) < min(i + n, j + m):
        raise ValueError("Need disjoint intervals")
    if kind == "clean":
        return page, page, (i, n), (j, m)
    if a == b or a in page or b in page or a in blank or b in blank:
        raise ValueError("Need two new pictures")
    f = page.copy()
    if kind == "whole":
        for left, size, ink in sorted([(i, n, a), (j, m, b)], reverse=True):
            f[left : left + size] = [ink]
        i, j = i - (m - 1 if j < i else 0), j - (n - 1 if i < j else 0)
        n = m = 1
    elif kind == "initial":
        f[i], f[j] = a, b
    elif kind == "single":
        f[(i, j)[int(rng.integers(2))]] = a
    elif kind == "outside":
        away = [
            k for k, x in enumerate(page) if x not in blank and not (i <= k < i + n or j <= k < j + m)
        ]
        first, second = rng.choice(away, 2, replace=False)
        f[first], f[second] = a, b
    else:
        raise ValueError("Unknown substitution")
    exchange = {a: b, b: a}
    z = [exchange.get(x, x) for x in f]
    return f, z, (i, n), (j, m)


def stats(p, q, v, w):
    i, n = v
    j, m = w
    assert 0 <= i < i + n <= len(p) and 0 <= j < j + m <= len(p)
    return (len(q), len(p), 96 * (len(q) + i) + n - 1)


def schedule(n, en, pictures, steps=STEPS):
    if min(n - en, en, pictures) < 2:
        raise ValueError("Insufficient rows")
    rng = np.random.Generator(np.random.PCG64(SEED))
    order = np.column_stack(
        (cycles(en, rng, steps * 2).reshape(-1, 2), en + cycles(n - en, rng, steps * 2).reshape(-1, 2))
    )
    # One independent intervention in each language. No replacement within each draw.
    codes = rng.integers(pictures, size=(steps, 2, 2))

    clash = codes[:, :, 1] == codes[:, :, 0]
    while clash.any():
        codes[:, :, 1][clash] = rng.integers(pictures, size=int(clash.sum()))
        clash = codes[:, :, 1] == codes[:, :, 0]
    return rng, order, codes


class Sheets:
    def __init__(self, cells, layout):
        self.pic, self.context = cells, layout
        self.offset = 0

    def add(self, q, a, b, loc1, loc2):
        m, t, label = stats(a, q, loc1, loc2)
        assert len(a) == len(b) and m + t <= 960 and 0 <= label // 96 + label % 96 < m + t
        xy = np.empty((m + t, 2), dtype="<i4")
        xy[:, 0], xy[:, 1] = q + a, q + b
        pos = positions(xy[:, 0], m)
        if a != b and not np.array_equal(positions(xy[:, 1], m), pos):
            raise ValueError("Exchange altered occurrence features")
        self.pic.write(xy.tobytes())
        self.context.write(pos.tobytes())
        record = [m, t, self.offset, label]
        self.offset += m + t
        return record

    def push(self, q, u, a, b, one, two):
        rows = [self.add(q, a, b, one, two), self.add(u, a, b, two, one)]
        return [[*r, alt] for alt in (0, 1) for r in rows]


def main(pin):
    start = perf_counter()
    root = cpu()
    doc = src.verify(pin)
    if REPORT.exists():
        raise ValueError("Already compiled")
    banks, raw = src.stores()
    ink = src.plate_images()
    keep = np.load(src.PALETTE, allow_pickle=False)
    assert np.array_equal(keep, src.unique(ink, banks)[0])
    bank = np.concatenate([*banks, (ink[keep].astype("f") / 255).astype("f2")], 0)
    cut = len(bank) - len(keep)
    blank = set(np.flatnonzero(~bank.any(axis=1)).tolist())
    roster = np.load(src.PAIRS, allow_pickle=False)
    en = doc["paragraphs"]["en"]
    assert (roster[:en, 0] == 0).all() and (roster[en:, 0] > 0).all()
    rng, order, codes = schedule(len(roster), en, len(keep))
    STORE.mkdir(parents=True, exist_ok=False)
    np.save(STORE / "bank.npy", bank, allow_pickle=False)
    labels = np.empty((STEPS, 2, 4, 4, 5), dtype="<i4")
    counts = Counter()
    with (STORE / "cells").open("xb") as pics, (STORE / "layout").open("xb") as locs:
        shelf = Sheets(pics, locs)
        for s, batch in enumerate(order):
            for slot, ix in enumerate(batch):
                source, x, y = map(int, roster[ix])
                lang = slot // 2
                assert lang == int(source > 0)
                counts[src.TASKS[source]] += 1
                pair = src.packet(*(recover(raw[lang], z, lang * len(banks[0])) for z in (x, y)))
                assert not isinstance(pair, str)
                q, u, p, i, n, j, m = pair
                clean = shelf.push(q, u, p, p, (i, n), (j, m))
                labels[s, 0, slot] = clean
                if slot % 2:
                    mode = MODES[(s + lang) % len(MODES)]
                    a, b = map(int, codes[s, lang] + cut)
                    assert not set([a, b]).intersection(q + u)
                    altered = views(p, i, n, j, m, mode, a, b, blank, rng)
                    labels[s, 1, slot] = shelf.push(q, u, *altered)
                    counts[mode] += 1
                else:
                    labels[s, 1, slot] = clean
            if (s + 1) % 1024 == 0:
                print("compiled", s + 1, shelf.offset, flush=True)
    np.save(STORE / "menu.npy", labels, allow_pickle=False)
    np.save(
        STORE / "lessons.npy",
        np.column_stack([order, codes.reshape(STEPS, -1)]).astype("<u4"),
        allow_pickle=False,
    )
    assert (STORE / "cells").stat().st_size == shelf.offset * 8
    assert (STORE / "layout").stat().st_size == shelf.offset * 18
    assert all(counts[z] == STEPS // 2 for z in MODES)
    report = dict(
        source=pin,
        code={k: sha(k) for k in BIND},
        files={k: sha(STORE / k) for k in FILES},
        seed=SEED,
        steps=STEPS,
        packets=dict(counts),
        distinct_pairs=len(np.unique(order)),
        distinct_images=len(np.unique(codes)),
        plates=sha256(ink[keep].tobytes()).hexdigest(),
        weighted_images=codes.size,
        cells=shelf.offset,
        bank=len(bank),
        samples=int(labels[:, 0, :, :, 0].size),
        positions=labels[:, :, :, :, :2].sum(axis=(0, 2, 3, 4)).tolist(),
        padded=STEPS * 16 * 960,
        cost=receipt(root, start),
    )
    assert report["cost"]["swap_bytes"] == 0
    write(REPORT, report)
    print(sha(REPORT), counts, report["cost"], flush=True)


def verify(pin):
    if not __debug__ or not pin or sha(REPORT) != pin:
        raise ValueError("Unregistered inputs")
    doc = read(REPORT)
    src.verify(doc["source"])
    assert doc["code"] == {k: sha(k) for k in BIND} and doc["steps"] == STEPS
    assert doc["files"] == {k: sha(STORE / k) for k in FILES}
    return doc


if __name__ == "__main__":
    main(*sys.argv[1:])
