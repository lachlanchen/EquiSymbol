"""An integer enclosure at every possible m + |truth| for the stored 42-node rule.

Here z,w are the exact values of the binary64 arrays, before any matrix
products. Uses floor and ceiling recurrences, never binary64 powers.
"""

import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from equisymbol.document_eye import bonds as d

B = 1 << 112


def fixed(f):
    m, n = float(f).as_integer_ratio()
    if not 0 < m < n <= B or B % n:
        raise ValueError("Unrepresentable coefficient")
    return m * (B // n)


def verify():
    nodes, weights = d.points()
    xs = list(map(fixed, nodes))
    ws = list(map(fixed, weights))
    max_err = 0
    at = 0
    low = ws[:]
    high = ws[:]
    ledger = sha256()
    for size in range(1, 2 * d.LIMIT + 1):
        a = size * sum(low)
        b = size * sum(high)
        assert 0 < a <= b
        err = max(B - a, b - B)
        assert err * 1_000_000 < 62 * B
        ledger.update(f"{size} {a} {b}\n".encode())
        if err > max_err:
            at = size
            max_err = err
        low = [m * z // B for m, z in zip(low, xs, strict=True)]
        high = [(m * z + B - 1) // B for m, z in zip(high, xs, strict=True)]
    return dict(
        nodes=[f.hex() for f in nodes],
        weights=[f.hex() for f in weights],
        scale=B,
        denominators=2 * d.LIMIT,
        worst=at,
        absolute_numerator=max_err,
        worst_relative_at_most=str(Fraction(max_err, B)),
        display=float(max_err / B),
        upper_ppm=62,
        bounds_sha256=ledger.hexdigest(),
        files={
            str(f): sha256(f.read_bytes()).hexdigest()
            for f in (
                Path(__file__).relative_to(Path.cwd()),
                d.SOURCE.relative_to(Path.cwd()),
                d.SOURCE.with_suffix(".py").relative_to(Path.cwd()),
            )
        },
    )


if __name__ == "__main__":
    result = verify()
    path = Path("evidence/stream-v1/reading-bonds/quadrature.json")
    with path.open("x") as f:
        f.write(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(result["display"], result["worst"], result["bounds_sha256"])
