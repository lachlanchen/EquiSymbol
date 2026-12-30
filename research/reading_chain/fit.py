"""Count training adjacencies and check the pruned solver against all 8,191 addresses."""

from collections import Counter
import math
import sys
from time import perf_counter
import numpy as np
import torch
from equisymbol import handwriting_page as app, chain_camera as camera
from equisymbol.reading_chain import Links
from equisymbol import visual_grid as g
from research.paired_type import material as m, study as old
from . import study as s
from .study import c

TABLE = "transitions.npz"
CLOSURE = (
    "equisymbol/handwriting_page.py",
    "equisymbol/paired_type.py",
    "equisymbol/paired_capture.py",
    "equisymbol/visual_grid.py",
    "equisymbol/line_encoder.py",
    "equisymbol/line_capture.py",
    "equisymbol/line_alphabet.py",
    "research/paired_type/material.py",
    "research/paired_type/study.py",
)


def learn(data):
    n = m.REAL
    assert n == 65536 and m.LENGTH == 24
    assert data["samples"]["actual"] == n
    assert data["sizes"] == [32, 768]
    assert (g.EXT, g.N, g.COLS) == (96, 8192, 64)
    addr = np.fromfile(old.file(data, m.CODES), dtype="<u2", count=n * 24).reshape(
        n, 24
    )
    assert addr.min() > 0 and addr.max() < g.SIZE
    hole = data["literal"]
    start = perf_counter()
    edges = Links.learn(addr, g.EXT, g.N, hole)
    edges.save(s.W / TABLE)
    elapsed = perf_counter() - start
    digest = c.sha(s.W / TABLE)
    restore = Links.load(s.W / TABLE, digest, g.N)
    assert np.array_equal(restore.values, edges.values) and np.array_equal(
        restore.keys, edges.keys
    )

    # Independent count and scalar logarithm in the original physical addresses.
    pairs = Counter()
    left = Counter()
    right = Counter()
    for line in addr.tolist():
        for i, j in zip(line, line[1:]):
            if min(i, j) >= g.EXT and hole not in (i, j):
                pairs[(i, j)] += 1
                left[i] += 1
                right[j] += 1
    assert len(pairs) + 1 == len(edges.keys)
    total = sum(pairs.values())
    for label, w in zip(
        edges.keys[:-1].tolist(), edges.values[:-1].tolist(), strict=True
    ):
        i = g.EXT + label // g.N
        j = g.EXT + label % g.N
        k = pairs[i, j]
        assert k > 0
        value = min(3.0, math.log1p(total * k * k / ((k + 4) * left[i] * right[j])))
        assert round(4096 * value) == w
    return (
        restore,
        digest,
        dict(
            learning_s=elapsed,
            lines=n,
            possible=n * 23,
            observed=total,
            starting=len(left),
            ending=len(right),
            distinct=len(pairs),
            singleton=sum(k == 1 for k in pairs.values()),
            positive=int(np.count_nonzero(edges.values)),
            saturated=int(np.sum(edges.values == 12288)),
            bytes=(s.W / TABLE).stat().st_size,
            arrays=sum(a.nbytes for a in (edges.keys, edges.values, edges.offset)),
            course=c.digest(addr.tobytes()),
            independent=True,
        ),
    )


def all_sites(labels, axes, rows, columns, gains, hole):
    """Every address and every observed link. No coordinate or score pruning."""
    size = 8192
    penalties = []
    for k, u, v in zip(labels, *axes, strict=True):
        x, y = divmod(int(k) - 96, 64)
        a = np.rint(np.maximum(0.0, u[x] - u) * 4096).astype(np.int64)
        b = np.rint(np.maximum(0.0, v[y] - v) * 4096).astype(np.int64)
        penalties.append((a[:, None] + b).reshape(-1))
    scale = len(labels) + 1

    def value(j):
        result = -penalties[j] * scale - 1
        result[int(labels[j]) - 96] += 1
        result[hole - 96] = -(1 << 55)
        return result

    positions = []
    bonus = gains * scale
    state = value(0)
    for j in range(1, len(labels)):
        top = state.argmax()
        prev = np.full(size, top, dtype=np.int32)
        new = np.full(size, state[top])
        trial = state[rows] + bonus
        np.maximum.at(new, columns, trial)
        prev[new > state[top]] = size
        winners = trial == new[columns]
        np.minimum.at(prev, columns[winners], rows[winners])
        state = new + value(j)
        positions.append(prev)
    ans = [int(state.argmax())]
    for ptr in reversed(positions):
        ans.append(int(ptr[ans[-1]]))
    return np.array(ans[::-1]) + 96


def replay(data, cpu, links):
    eye = app.camera(cpu["optics"])
    cam = camera.Camera(eye, links)
    assert cam.hole == data["literal"]
    x = np.fromfile(old.file(data, m.IMAGES), "u1", count=16 * 32 * 768).reshape(
        16, 32, 768
    )
    x = torch.from_numpy(x)
    with torch.inference_mode():
        _, native = eye.network(x)
    ids, fields = camera.frames(eye.network, x)
    assert np.array_equal(ids, native.numpy())
    tally = Counter()
    a, b = divmod(links.keys[:-1], 8192)
    w = links.values[:-1].astype(np.int64)
    runner = 0.0
    exact = Counter()
    for i, row in enumerate(ids):
        raw = tuple(z[i] for z in fields)
        t0 = perf_counter()
        choices = cam.analyze(row, raw, s.ARMS, tally)
        runner += perf_counter() - t0
        starts = [k for k in range(len(row)) if k == 0 or row[k] != row[k - 1]]
        edges = list(zip(starts, [*starts[1:], len(row)]))
        groups = [(u, v) for u, v in edges if row[u]]
        labels = np.array([row[u] for u, _ in groups], dtype=int)
        assert np.array_equal(choices["local"], labels)
        fields_by_site = [
            np.array([q[u:v].astype(float).mean(0) for u, v in groups]) for q in raw
        ]
        for mode in ("forward", "backward"):
            whole = labels.copy()
            start = None
            for j, t in enumerate([*labels, 0]):
                if t >= 96 and t != cam.hole:
                    if start is None:
                        start = j
                elif start is not None:
                    pair = (a, b) if mode == "forward" else (b, a)
                    whole[start:j] = all_sites(
                        labels[start:j],
                        [q[start:j] for q in fields_by_site],
                        *pair,
                        w,
                        cam.hole,
                    )
                    exact["positions"] += j - start
                    exact["blocks"] += 1
                    start = None
            assert np.array_equal(choices[mode], whole)
            exact["lines"] += 1
        print(i + 1, exact["positions"], flush=True)
    assert exact["positions"] == 2 * tally["grid"] > 0
    return dict(timing=runner, pruned=dict(tally), unpruned=dict(exact), addresses=8191)


def main(pin):
    assert pin == s.ANCHOR
    t, b = s.begin(
        "fit", s.R / "fit.py", *CLOSURE, c.check(old.path("material"), s.hx.MATERIAL)
    )
    torch.set_num_threads(1)
    cpu, _, _ = s.anchor()
    data = old.read("material", s.hx.MATERIAL)
    assert data["files"][m.GRID] == cpu["optics"]["grid"]
    edges, sha, census = learn(data)
    check = replay(data, cpu, edges)
    s.finish(
        "fit",
        t,
        b,
        optics=cpu["optics"],
        literal=data["literal"],
        material=s.hx.MATERIAL,
        files={TABLE: sha},
        count=census,
        replay=check,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
