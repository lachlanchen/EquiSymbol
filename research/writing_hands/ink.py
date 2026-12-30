"""Compile aligned examples from the original training drawings. Never read the development bank."""

from collections import Counter
import sys
import io
import os

import cv2
import numpy as np

from research import stream_brush_data as src
from research.paired_type import material as m, study as previous
from equisymbol import visual_grid as grid

from . import study as s
from .study import c

ATLAS = "surfaces.u8"
TRAIN = "composition.i32"
TRACE = "addresses.npy"
SIDE = 28
# Relative weight for each line's first choice. Seven historical styles share one vote.
WEIGHTS = (1,) * 7 + (21, 28, 7, 7, 42)
CATEGORIES = ("plain", "history", "hand", "brush", "manuscript")


def plain(ch):
    out = np.zeros((SIDE, SIDE), "u1")
    if ch is None:
        out[4:24, 4:24] = np.indices((20, 20)).sum(0) % 2 * 255
    elif not ch.isspace():
        pic, (left, top), delta = m.stamp(0, 26, ch)
        if not pic.any():
            raise ValueError("Plain drawing unavailable")
        y, x = top + 23, left + round((SIDE - delta) / 2)
        h, w = pic.shape
        vb, ve = max(y, 0), min(y + h, SIDE)
        hb, he = max(x, 0), min(x + w, SIDE)
        if vb >= ve or hb >= he:
            raise ValueError("Empty mark")
        out[vb:ve, hb:he] = pic[vb - y : ve - y, hb - x : he - x]
        assert out.any()
    return out


def plan(target, style, letter, seed, epochs):
    """For each line prefer one consistent source, then try another brush face or print."""
    rng = np.random.default_rng(seed)
    size = grid.SIZE
    z = style.astype("i8") * size + letter
    ids = np.argsort(z, kind="stable")
    counts = np.bincount(z, minlength=size * len(WEIGHTS)).reshape(len(WEIGHTS), size)
    begin = counts.cumsum().reshape(counts.shape) - counts
    weights = np.array(WEIGHTS)
    for _ in range(epochs):
        requested = rng.choice(
            len(WEIGHTS), size=(len(target), 1), p=weights / weights.sum()
        )
        backup = rng.choice([8, 9, 10], size=(len(target), 1), p=[0.6, 0.2, 0.2])
        via = np.where(counts[requested, target], requested, backup)
        n = counts[via, target]
        # Keep some ordinary print and punctuation in the same line.
        use = (rng.random(target.shape) < 0.92) & (n > 0)
        shift = rng.integers(np.maximum(n, 1))
        pick = begin[via, target] + shift
        chosen = np.where(use, size + ids[np.where(use, pick, 0)], target).astype("<i4")
        np.testing.assert_array_equal(letter[chosen[use] - size], target[use])
        yield chosen


def dependencies():
    return [
        s.R / "ink.py",
        *m.files(),
        "research/stream_brush_data.py",
        "research/stream_brush_fonts.py",
        c.check(src.DATA, s.WRITING),
        m.FACES[0][0],
        c.check(previous.path("material"), s.MATERIAL),
        c.check(previous.path("pair"), s.STOCK),
        c.check(previous.path("check"), s.CHECK),
    ]


def make(alpha):
    letters, rows, (history, extra) = src.verified(s.WRITING)
    path = s.W / ATLAS
    assert not path.exists()
    desc = []
    counts = Counter()
    with path.open("xb") as out:
        for value in alpha.keys:
            out.write(plain(value).tobytes())
        for j, r in enumerate(rows):
            k = alpha.codes.get(r["c"])
            if k is None or r["origin"] == "print":
                continue
            idx = r["i"]
            origin = CATEGORIES.index(r["origin"])
            sty = r["style"]
            assert 0 <= sty < len(WEIGHTS) and origin > 0
            assert src.STYLES[sty] not in {"LongCang", "print"}
            assert letters[r["label"]] == r["c"] == alpha.keys[k] and k != alpha.escape
            assert (idx < len(history)) == (origin == 1)
            tile = history[idx] if idx < len(history) else extra[idx - len(history)]
            a = cv2.resize(tile, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
            assert np.any(a) and np.ptp(a) > 0
            desc.append((j, k, sty, origin, idx))
            out.write(a.tobytes())
            counts[src.STYLES[sty]] += 1
    assert path.stat().st_size == (len(desc) + grid.SIZE) * SIDE * SIDE
    return np.asarray(desc, dtype="<i4"), counts


def main(pin):
    if pin != s.PLAN:
        raise ValueError(pin)
    t, b = s.begin("ink", *dependencies())
    cv2.setNumThreads(1)
    data = previous.read("material", s.MATERIAL)
    report = previous.read("pair", s.STOCK)
    assert report["grid"] == data["files"][m.GRID]
    alpha = grid.Grid.load(previous.file(data, m.GRID), report["grid"])
    y = np.fromfile(
        previous.file(data, m.CODES), dtype="<u2", count=m.N * m.LENGTH
    ).reshape(m.N, m.LENGTH)
    assert y.min() > 0 and y.max() < grid.SIZE
    desc, counts = make(alpha)
    value = io.BytesIO()
    np.save(value, desc, allow_pickle=False)
    files = {
        TRACE: c.install(s.W / TRACE, lambda f: f.write(value.getvalue())),
        ATLAS: c.sha(s.W / ATLAS),
    }
    print("atlas", len(desc), dict(counts), flush=True)
    n = np.zeros(grid.SIZE + len(desc), dtype="i8")
    with (s.W / TRAIN).open("xb") as out:
        for i, index in enumerate(plan(y, desc[:, 2], desc[:, 1], s.SEED, s.EPOCHS)):
            out.write(index.tobytes())
            n += np.bincount(index.ravel(), minlength=len(n))
            print("pass", i + 1, int((index >= grid.SIZE).sum()), flush=True)
    files[TRAIN] = c.sha(s.W / TRAIN)
    tally = {
        k: int(n[grid.SIZE :][desc[:, 3] == j].sum())
        if j
        else int(n[: grid.SIZE].sum())
        for j, k in enumerate(CATEGORIES)
    }
    assert sum(tally.values()) == y.size * s.EPOCHS and all(tally.values())
    assert os.stat(s.W / TRAIN).st_size == s.EPOCHS * y.size * 4
    s.finish(
        "ink",
        t,
        b,
        files=files,
        grid=report["grid"],
        forms=len(n),
        used_variants=int((n[grid.SIZE :] > 0).sum()),
        distinct=int(len(np.unique(desc[:, 1]))),
        counts=counts,
        usage=tally,
        epochs=s.EPOCHS,
        address_fields=["row", "code", "style", "origin", "slot"],
        labels=c.digest(y.tobytes()),
        target_letters=y.size,
    )


if __name__ == "__main__":
    main(sys.argv[1])
