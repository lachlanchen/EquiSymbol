"""Rebuild the completion relaxation in integer arithmetic on a larger search range."""

from collections import Counter
from fractions import Fraction


def verify(text, reference, result):
    p, r = (" ".join(word.casefold().split()) for word in (text, reference))
    n = min(len(r), 6)
    if not n:
        assert result.upper == result.immediate == result.loose == 0
        return

    def words(s, k):
        return Counter(zip(*(s[i:] for i in range(k))))

    classes = []
    for k in range(1, n + 1):
        a, b = words(p, k), words(r, k)
        remaining = b - a
        extras = sum((a - b).values())
        bad = []
        possible = set()
        for word in remaining:
            for j in range(1, k):
                possible.add(word[:j])
        for cut in range(max(0, len(p) - k + 1), len(p)):
            old = tuple(p[cut:])
            if old not in possible:
                bad.append(k - len(old))
        classes.append((sum(b.values()), extras, bad))
    fixed = Fraction()
    loose = Fraction()
    best = Fraction()
    last, witness = Fraction(), None
    assert 0 <= result.maximizing_length <= result.horizon
    final = len(r) + 2 * n
    assert result.horizon <= final
    for m in range(final + 1):
        total = Fraction()
        for k, (count, excess, bad) in enumerate(classes, start=1):
            u = max(0, len(p) + m - k + 1)
            hits = min(count, u - excess - sum(int(i <= m) for i in bad))
            assert hits >= 0
            total += Fraction(5 * hits, u + 4 * count)
            if not m:
                loose += Fraction(5 * count, 5 * count + excess)
        if not m:
            fixed = total
        if m == result.maximizing_length:
            witness = total
        if total > best:
            best = total
        if m > result.horizon:
            assert total <= last
        last = total
    assert witness is not None
    assert abs(float((best - witness) / n)) < 1e-13
    for exact, value in zip(
        (fixed, best, loose), (result.immediate, result.upper, result.loose), strict=True
    ):
        assert abs(float(exact / n) - value) < 1e-13
