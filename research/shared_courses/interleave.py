"""Integer check on the prefix balance of a union of course schedules."""

from fractions import Fraction


def schedule(counts):
    sizes = tuple(counts)
    if not sizes or not all(
        isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in sizes
    ):
        raise ValueError("Nonempty courses of positive integral length required")
    return [
        (i, j)
        for _, i, j in sorted(
            (Fraction(2 * j + 1, 2 * n), i, j)
            for i, n in enumerate(sizes)
            for j in range(n)
        )
    ]


def certify(counts, plan):
    """Check the midpoint condition even for tied batches, using integers only."""
    sizes = tuple(counts)
    total = sum(sizes)
    used = [0] * len(sizes)
    maximum = used.copy()
    if len(plan) != total or any(n <= 0 for n in sizes):
        raise ValueError("Wrong batch count")
    previous = None
    for step, (i, j) in enumerate(plan, 1):
        if not 0 <= i < len(sizes) or j != used[i] or j >= sizes[i]:
            raise ValueError("Batch mismatch")
        used[i] += 1
        slot = (2 * j + 1, 2 * sizes[i])
        if previous:
            a, b, r = previous
            if a * slot[1] > b * slot[0] or (a * slot[1] == b * slot[0] and r >= i):
                raise ValueError("Order mismatch")
        previous = (*slot, i)
        for r, (count, n) in enumerate(zip(used, sizes, strict=True)):
            if abs(count * slot[1] - slot[0] * n) > slot[1] // 2:
                raise ValueError("Prefix out of order")
        for r, (count, n) in enumerate(zip(used, sizes, strict=True)):
            delta = abs(total * count - step * n)
            assert 2 * delta <= total + (len(sizes) - 2) * n
            maximum[r] = max(maximum[r], delta)
    assert tuple(used) == sizes
    return dict(
        steps=total,
        peak_numerators=maximum,
        denominator=total,
        peak_batches=[x / total for x in maximum],
        bounds=[(total + (len(sizes) - 2) * n) / (2 * total) for n in sizes],
    )
