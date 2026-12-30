"""Numerical checks independent of the suffix sort and power-sum product."""

from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np


@dataclass(frozen=True)
class Alternative:
    start: int
    stop: int
    rate: float
    slot: float
    count: int


def inventory(keys, band):
    n = len(keys)
    assert band.shape == (n, 96) and np.all(np.isfinite(band)) and band.min() >= 0
    assert not np.triu(band[::-1][:96], 1).any()
    values = band.copy()
    parallel = {}
    labels = {}
    codes = np.array([labels.setdefault(t, len(labels)) for t in keys])
    rank = codes
    # At length j+1, pair the rank for j glyphs with one more ID. Once
    # they are unique, no longer substring can have two occurrences.
    for j in range(min(96, n)):
        if j:
            rank = rank[:-1] * (n + 1) + codes[j:]
        _, first, inv, sizes = np.unique(
            rank, return_inverse=True, return_index=True, return_counts=True
        )
        if len(first) == len(rank):
            break
        rank = inv.ravel()
        seq = np.argsort(rank, kind="stable")
        offsets = np.cumsum(sizes) - sizes
        col = values[:, j]
        for g in np.flatnonzero(sizes > 1).tolist():
            offsets_g = offsets[g]
            rows = seq[offsets_g : offsets_g + sizes[g]]
            x = col[rows]
            num = np.count_nonzero(x)
            if not num:
                continue
            start = rows[x.argmax()]
            col[rows] = 0.0
            col[start] = math.fsum(x)
            parallel[int(start), j] = int(num)
    i, j = np.nonzero(values)
    rates = values[i, j]
    assert len(i) > 0
    pos = np.lexsort((j, i, -rates))

    def word(a):
        y = pos[a]
        k = int(i[y])
        w = int(j[y])
        return Alternative(k, k + w + 1, rates[y], band[k, w], parallel.get((k, w), 1))

    return rates[pos], word


@lru_cache(maxsize=256)
def nodes(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w


def curves(rates, k):
    # All factors, no log series or run pruning. Use an independently
    # constructed positive rule at an order strictly above production.
    p = -np.expm1(-rates)
    mu = float(np.sum(p))
    q = int(np.ceil((k + 2 * mu + 70) / 2))
    if q <= 150:
        x, w = nodes(q)
    else:
        from scipy.special import roots_legendre

        u, w = roots_legendre(q)
        x = (u + 1) / 2
    logs = np.zeros_like(x)
    for j in range(0, len(p), 8192):
        logs += np.log1p((x - 1)[:, None] * p[None, j : j + 8192]).sum(axis=1)
    ans = [math.exp(-math.fsum(rates))]
    base = w * np.exp(logs)
    factors = np.zeros_like(x)
    for t in p[:k]:
        factors += t / (1 + (x - 1) * t)
        base *= x
        ans.append(float((base * factors).sum()))
    return np.array(ans)


def verify(keys, band, result):
    rates, word = inventory(keys, band)
    assert result["types"] == len(rates) and result["total"] == math.fsum(rates)
    u = np.array(result["utility"])
    k = len(u) - 1
    p = -np.expm1(-rates)
    mean = math.fsum(p)
    assert 1 <= k <= len(rates) and abs(result["mean"] - mean) < 1e-11
    if k < len(rates):
        assert 2 * math.fsum(p[: k + 1]) / (k + 1) < result["lower"]
    f = curves(rates, k)
    gap = float(abs(u - f).max())
    assert gap < 5e-11
    positive = int(f[1:].argmax() + 1)
    counts = dict(
        mode=int(np.count_nonzero(rates > math.log(2))),
        parts=int(f.argmax()),
        existence=positive if f[0] < 0.5 else 0,
        required=positive,
    )
    if len(rates) == 1 and rates[0] == math.log(2):
        counts.update(parts=0, existence=0)
    assert counts == result["sizes"]
    assert len(result["ranking"]) == max(counts.values())
    for j, t in enumerate(result["ranking"]):
        v = word(j)
        assert t == dict(
            start=v.start, end=v.stop, mass=v.rate, witness=v.slot, places=v.count
        )
    for name, n in counts.items():
        same = math.fsum(math.log(-math.expm1(-r)) for r in rates[:n]) - math.fsum(
            rates[n:]
        )
        assert abs(same - result["log_exact"][name]) < 1e-10
    assert f[positive] + 1e-10 >= result["lower"]
    return gap
