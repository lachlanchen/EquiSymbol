"""Independent integer MAP and measurement tests for fixed glyph sites."""

from collections import Counter
from hashlib import sha256
from itertools import product
import math

import numpy as np
import pytest

from equisymbol.reading_chain import UNIT, MAXIMUM, Links, Slot, read_line, solve


def test_address_counts(tmp_path):
    data = np.array([[4, 6, 7, 5], [9, 5, 6, 7], [3, 5, 6, 7], [6, 5, 6, 7]])
    edges = Links.learn(data, 4, 6, 9)
    pairs = Counter(
        (int(u) - 4, int(v) - 4)
        for row in data
        for u, v in zip(row, row[1:])
        if 4 <= u < 9 and 4 <= v < 9
    )
    target = tmp_path / "edges.npz"
    edges.save(target)
    pin = sha256(target.read_bytes()).hexdigest()
    restored = Links.load(target, pin, 6)
    for a, b in product(range(6), repeat=2):
        count = pairs[a, b]
        left = sum(n for (u, v), n in pairs.items() if u == a)
        right = sum(n for (u, v), n in pairs.items() if v == b)
        weight = (
            0
            if not count
            else round(
                UNIT
                * min(
                    3.0,
                    math.log(
                        1
                        + count
                        / (count + 4)
                        * sum(pairs.values())
                        * count
                        / (left * right)
                    ),
                )
            )
        )
        assert restored.lookup(a, b) == restored.lookup(b, a, True) == weight
    with pytest.raises(ValueError):
        Links.load(target, pin, 7)
    target.write_bytes(target.read_bytes() + b"other")
    with pytest.raises(ValueError):
        Links.load(target, pin, 6)


def test_pruning_and_dp_against_all_paths():
    rng = np.random.default_rng(31)
    for trial in range(120):
        length = 1 + trial % 5
        hole = trial % 6
        allowed = [k for k in range(6) if k != hole]
        links = rng.integers(0, 4, (6, 6)) * UNIT
        edges = Links(6, np.arange(36, dtype=np.int32), links.ravel().astype(np.uint16))
        anchors = rng.choice(allowed, length)
        axes = [rng.integers(-9, 3, (length, n)).astype(float) for n in (2, 3)]
        graph = [
            Slot.from_axes(
                anchor, axes[0][i], axes[1][i], hole, int(i > 0) + int(i + 1 < length)
            )
            for i, anchor in enumerate(anchors)
        ]
        penalty = {}
        for i, x in enumerate(anchors):
            for y in allowed:
                penalty[i, y] = sum(
                    round(UNIT * max(0.0, a[i, m] - a[i, n]))
                    for a, m, n in zip(axes, divmod(x, 3), divmod(y, 3))
                )
        for reverse in (False, True):

            def objective(path):
                value = sum(penalty[i, k] for i, k in enumerate(path))
                for a, b in zip(path, path[1:]):
                    value -= int(links[b, a] if reverse else links[a, b])
                return (
                    value,
                    sum(int(a != b) for a, b in zip(path, anchors)),
                    path[::-1],
                )

            paths = list(product(allowed, repeat=length))
            best = min(map(objective, paths))
            got = solve(graph, edges, reverse)
            assert (
                got.labels == best[2][::-1]
                and got.units == -best[0]
                and got.changes == best[1]
            )
            for path in paths:
                if objective(path)[0] == best[0]:
                    assert all(v in cell.labels for cell, v in zip(graph, path))


def test_ties_hole_and_outside():
    links = Links(6, np.array([1, 7, 9], np.int32), np.array([MAXIMUM] * 3, np.uint16))
    labels = np.asarray([0, 1, 4, 6, 8, 3, 3, 4], np.int32)
    rows = np.zeros((8, 2))
    cols = np.zeros((8, 3))
    # 3 + 5 = 8 is a visible unknown, and the first two marks are not grid addresses.
    counts = Counter()
    paths = read_line(
        labels, rows, cols, 3, 8, links, ("local", "backward", "forward"), counts
    )
    assert np.array_equal(paths["local"], labels) and counts["blocks"] == 2
    assert counts["forward_changes"] == 1 and tuple(paths["forward"][-3:]) == (3, 4, 4)
    for _, p in paths.items():
        assert np.array_equal(p[:2], labels[:2]) and p[4] == 8
    # Retain equal upper bounds at an end site.
    x = Slot.from_axes(1, np.array([0.0, -3.0]), np.array([-1.0, 0.0, -3.0]), 5, 1)
    assert 4 in x.labels and 2 in x.labels and 3 not in x.labels


def test_dispersed_fallback_and_ties(monkeypatch):
    import equisymbol.reading_chain as law

    n = 415
    rng = np.random.default_rng(304)
    key = np.flatnonzero(rng.random(n * n) < 0.17).astype(np.int32)
    gains = rng.integers(0, 5, len(key), dtype=np.uint16)
    edges = Links(n, key, gains)
    monkeypatch.setattr(law, "WORK", 523)
    for j in range(24):
        left = np.unique(rng.integers(n, size=n + 30, dtype=np.int32))
        right = np.unique(rng.integers(n, size=n - 30, dtype=np.int32))
        sc = (
            rng.integers(-3, 1, len(left)) * 145
            if j
            else np.full(len(left), -(10**15), np.int64)
        )
        if j:
            sc[1::5] -= 10**10
        for rev in (False, True):
            seen = Counter()
            best, prev = law.transition(sc, left, right, edges, 145, rev, seen)
            raw = sc + 145 * edges.lookup(left, right[:, None], rev).astype(np.int64)
            assert np.array_equal(raw.max(axis=1), best)
            assert np.array_equal(raw.argmax(axis=1), prev)
            assert seen["sparse"] == 1 and seen["evaluated"] < raw.size


def test_scales_for_repeated_sites():
    from equisymbol.chain_camera import segments

    x = np.array([0, 3, 3, 3, 4, 4, 0, 4, 0])
    rows = np.arange(18).reshape(9, 2)
    labels, (a, b) = segments(x, (rows, rows[:, :1]))
    assert labels.tolist() == [3, 4, 4]
    assert np.array_equal(b.ravel(), np.array([4.0, 9.0, 14.0]))
    assert np.array_equal(a[:, 1], b.ravel() + 1.0)
    labels, (a,) = segments(np.zeros(9, int), (rows,))
    assert not len(labels) and a.shape == (0, 2)


def test_captured_axes_match_original_network():
    import torch
    from equisymbol.chain_camera import frames
    from equisymbol.paired_type import Eye
    from equisymbol import visual_grid as g

    torch.manual_seed(17)
    net = Eye("pair").eval()
    batch = torch.randint(256, (2, 32, 520), dtype=torch.uint8)
    with torch.inference_mode():
        net.map.bias.add_(30 * net.contrast[-1])
        _, prior = net(batch)
        path, (rows, cols) = frames(net, batch)
        assert (path >= g.EXT).any() and np.array_equal(path, prior.numpy())
        assert rows.shape == (*path.shape, 128) and cols.shape == (*path.shape, 64)
        net.map.bias.sub_(60 * net.contrast[-1])
        empty, scales = frames(net, batch)
        assert not (empty >= g.EXT).any() and all(np.all(a == 0) for a in scales)
