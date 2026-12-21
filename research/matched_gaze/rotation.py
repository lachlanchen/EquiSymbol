"""Exact page-level interventions. No inference or validation labels."""

from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from math import fsum
from operator import index

SEED = 1200415


def donors(pages):
    """One cycle in a fixed, source-only order on each image."""
    addresses = defaultdict(list)
    for i, page in enumerate(pages):
        key = f"reading-field/{SEED}/{page}/{i}".encode("utf8")
        addresses[page].append((sha256(key).hexdigest(), i))
    result = [None] * len(pages)
    for records in addresses.values():
        seq = [i for _, i in sorted(records)]
        for i, j in zip(seq, seq[1:] + seq[:1], strict=True):
            result[i] = j
    return result


def check(pages, sigma):
    if len(pages) != len(sigma) or sorted(map(index, sigma)) != list(range(len(pages))):
        raise ValueError("A bijective reassignment is required")
    counts = Counter(pages)
    for i, j in enumerate(sigma):
        if pages[i] != pages[j] or (i == j) != (counts[pages[i]] == 1):
            raise ValueError(
                "Expected a different donor on the same image unless alone"
            )
    return counts


def certificate(address, donation, differences):
    """Weighted squared bound and an exact rational coefficient for one image."""
    n = len(address)
    if not n or len(differences) != n or Counter(address) != Counter(donation):
        raise ValueError("The page and region frequencies have to be identical")
    gap = fsum(differences)
    used = Counter()
    for u, v, d in zip(address, donation, differences, strict=True):
        if u == v:
            if d != 0:
                raise ValueError("A repeat gave two different scores")
        else:
            used[u] += 1
            used[v] += 1
    counts = Counter(address)
    cost = sum((Fraction(t, counts[j]) for j, t in used.items()), Fraction())
    assert 0 <= cost <= 2 * len(counts)
    return dict(
        distinct=len(counts),
        changed=sum(used.values()) // 2,
        budget=[cost.numerator, cost.denominator],
        raw_sum=gap,
        scaled_sum=gap * (n - 1) / n,
        squared=gap**2 / float(n * n * cost) if cost else 0.0,
    )
