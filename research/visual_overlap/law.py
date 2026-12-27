"""All scores are overlap of sites, before interpreting any mark."""

import itertools
import time
import numpy as np
from equisymbol.document_eye import overlap as ov

PROB = np.asarray([0.23, 0.24, 0.13, 0.11, 0.18, 0.11])
EPS = 1e-10


def longest(a):
    changes = np.diff(np.pad(a.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    if not len(starts):
        return 0, 0
    at = np.argmax(ends - starts)
    return starts[at], ends[at]


def mixture(a):
    m = int(a.sum())
    assert 1 <= m <= len(a)
    i, j = longest(a)
    half = np.zeros_like(a)
    half[i : i + (j - i + 1) // 2] = True
    delta = max(1, m // 4)
    i, j = longest(~a)
    extended = a.copy()
    extended[i : min(i + m, j)] = True
    return np.stack(
        [a, half, np.roll(a, -delta), np.roll(a, delta), extended, np.ones_like(a)]
    )


def expected(y, p, positions):
    return float(
        p @ (2 * y[:, positions].sum(axis=-1) / (len(positions) + y.sum(axis=-1)))
    )


def moments(y, p):
    n = y.sum(axis=1)
    return (y.T * p) @ ov.phi(n)


def direct(y, p):
    n = y.shape[1]
    size = y.sum(axis=1)
    b = np.ascontiguousarray(y, dtype=np.float64)
    return ov.maximize(
        n, np.arange(1, n + 1), lambda k: (2 * p / (k[:, None] + size)) @ b
    )


def population(y, p):
    check = time.perf_counter
    assert (
        np.array_equal(y, y.astype(bool))
        and abs(1 - p.sum()) < 1e-12
        and np.all(p >= 0)
    )
    n = y.shape[1]
    t = check()
    true = direct(y, p)
    t1 = check()
    v = moments(y, p)
    t2 = check()
    compact = ov.select(v, full=True)
    t3 = check()
    grid = ov.select(v)
    t4 = check()
    plug = ov.marginal(p @ y)
    t5 = check()
    reference = expected(y, p, true.positions)
    assert abs(true.value - reference) < EPS

    def evaluate(choice):
        positions = choice.positions
        m = expected(y, p, positions)
        assert abs(choice.value - m) < m * ov.PAIR_ERROR + EPS
        return dict(
            k=len(positions),
            given=choice.value,
            actual=m,
            regret=reference - m,
            size_ties=choice.size_ties,
            extra_at_cutoff=choice.cutoff_ties,
            changed=not np.array_equal(positions, true.positions),
        )

    a, b, c = (evaluate(ch) for ch in (true, compact, grid))
    assert -EPS <= b["regret"] <= 2 * ov.PAIR_ERROR + EPS
    assert -EPS <= c["regret"] <= 2 * ov.PAIR_ERROR + ov.GRID_ERROR + EPS
    s = expected(y, p, plug)
    assert s <= reference + EPS
    widths = ov.grid(n)
    limit = min(n, 128)
    # Logical array sizes. BLAS scratch and allocator caches are separate.
    return dict(
        n=n,
        sizes=len(widths),
        support=y.sum(axis=1).tolist(),
        seconds=dict(
            full_exact=t1 - t,
            field=t2 - t1,
            full_search=t3 - t2,
            grid_search=t4 - t3,
            plugin=t5 - t4,
        ),
        exact=a,
        full=b,
        grid=c,
        plugin=dict(
            k=len(plug),
            actual=s,
            regret=reference - s,
            changed=not np.array_equal(plug, true.positions),
        ),
        storage=dict(
            dense_joint=n * n * 8,
            field=v.nbytes,
            sparse_event_indicator=y.nbytes,
            law=p.nbytes,
            float64_event_buffer=y.size * 8,
            scores_and_ranked=limit * n * 16,
            grid_scores_and_ranked=min(limit, len(widths)) * n * 16,
        ),
    )


def subsets(n):
    return np.array(list(itertools.product([False, True], repeat=n))[1:])


def check_small():
    count = 0
    gaps = [0.0, 0.0]
    trials = 0
    rng = np.random.default_rng(512060)
    for n in range(1, 9):
        actions = subsets(n)
        size = actions.sum(axis=1)
        scores = (2 * actions.astype(int) @ actions.T) / (size[:, None] + size)
        for j in range(25):
            if j == 0:
                p = np.ones(len(actions))
            elif j == 1:
                p = (size == 1).astype(float)
            elif j == 2:
                p = (size == n).astype(float)
            else:
                p = rng.integers(0, 1000, size=len(actions)) + 1
            p = p / p.sum()
            value = scores @ p
            m = moments(actions, p)
            predicted = (actions.astype(float) @ m * ov.phi(size)).sum(axis=1)
            true = direct(actions, p)
            got = ov.select(m, block=(1 + j % 5))
            assert abs(value.max() - true.value) < EPS
            assert abs(predicted.max() - got.value) < EPS
            assert np.all(np.abs(value - predicted) <= ov.PAIR_ERROR * value + EPS)
            count += len(actions)
            trials += 1
            gaps[0] = max(gaps[0], abs(float(true.value - value.max())))
            gaps[1] = max(gaps[1], abs(float(got.value - predicted.max())))
    return dict(trials=trials, actions=count, max_exact=gaps[0], max_compact=gaps[1])


def bounds():
    n = ov.LIMIT
    lengths = np.arange(1, n + 1)
    f = ov.phi(lengths)
    rem = np.prod(
        (lengths[:, None] - ov.PIVOTS) / (lengths[:, None] + ov.PIVOTS), axis=1
    )
    energy = np.sum(f * f, axis=-1) * lengths
    laws = ov.grid(n)
    worst = power = residual = 0
    max_loss = 0
    detail = None
    for start in range(0, n, 128):
        stop = start + 128
        ratio = (f[start:stop] @ f.T) * ((lengths[start:stop, None] + lengths) * 0.5)
        err = 1 - ratio
        residual = max(residual, np.abs(err - rem[start:stop, None] * rem).max())
        power = max(power, np.abs(err[:, ov.PIVOTS.astype(int) - 1]).max())
        a, b = np.unravel_index(np.abs(err).argmax(), err.shape)
        if abs(err[a, b]) > worst:
            worst = abs(err[a, b])
            pair = [int(start + a + 1), int(b + 1)]
    assert energy.max() <= 1 + 1e-13 and power < 1e-13 and residual < 1e-13
    assert worst <= ov.PAIR_ERROR and np.abs(rem).max() <= 1 / 33
    assert laws[0] == 1 and laws[-1] == n and np.all(laws[1:] > laws[:-1])
    covered = len(laws)
    for low, h in zip(laws, laws[1:]):
        for k in range(low + 1, h):
            covered += 1
            assert 32 * h <= 33 * low
            loss = (k - low) * (h - k) / (k * (h - low))
            if loss > max_loss:
                max_loss = loss
                detail = list(map(int, (low, k, h)))
    assert covered == n and max_loss <= ov.GRID_ERROR
    return dict(
        length_pairs=n * n,
        max_relative=float(worst),
        pair=pair,
        maximum_norm_squared=float(energy.max()),
        max_residual=float(residual),
        power_error=float(power),
        sizes=covered,
        grid=initial(laws),
        worst_rounding_bound=float(max_loss),
        lengths_at_worst_gap=detail,
    )


def initial(sizes):
    return dict(
        lengths=sizes.tolist(),
        count=len(sizes),
        first=int(sizes[0]),
        last=int(sizes[-1]),
    )
