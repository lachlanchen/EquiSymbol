"""A small advisory model over two sequences of visible marks.

The page and question are camera hypotheses. Neither has to be readable
as Unicode. Dimensions and every channel of the original drawing define
equality. Reversing the page here never changes the reader's own input.
"""

from collections import Counter
from dataclasses import dataclass
from math import exp, fsum, isfinite, log, log1p, prod

RUNS = (2, 4, 8, 12)
BASE = 4
LIMIT = 0.75


def keys(folio):
    return tuple((g.width, g.height, g.rgba) for g in folio.cells)


def falling(n, k):
    if not 0 <= k <= n:
        raise ValueError("Unexpected multiplicity")
    return prod(range(n - k + 1, n + 1))


def measurement(question, page, width):
    """Fraction of shared starts and log(1 + mean order likelihood ratio)."""
    m, n = len(question), len(page)
    if width < 1:
        raise ValueError("Run length must be positive")
    if width > m or width > n:
        return 0.0, 0.0
    occurrences = Counter(question[i : i + width] for i in range(m - width + 1))
    # Count only runs at which a match is possible. All other terms
    # have zero contribution, including impossible page patterns.
    shared = Counter(
        run for i in range(n - width + 1) if (run := page[i : i + width]) in occurrences
    )
    if not shared:
        return 0.0, 0.0
    instances = Counter(question)
    total = falling(m, width)
    weights = []
    for run, repeats in shared.items():
        ways = prod(falling(instances[g], u) for g, u in Counter(run).items())
        weights.append((occurrences[run] * repeats * total) / ways)
    u = m - width + 1
    return sum(occurrences[r] for r in shared) / u, log1p(
        fsum(weights) / (u * (n - width + 1))
    )


def features(query, document, confidence, length, *, reverse=False):
    if not (
        0 <= confidence <= 1
        and 0 < length <= len(document) <= 4096
        and 0 < len(query) <= 256
    ):
        raise ValueError("Invalid reading measurements")
    p = max(1e-6, min(1 - 1e-6, confidence))
    values = [log(p) - log1p(-p), log(len(document)), log(len(query)), log(length)]
    page = document[::-1] if reverse else document
    for width in RUNS:
        values.extend(measurement(query, page, width))
    return values


@dataclass(frozen=True)
class Model:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weight: tuple[float, ...]
    intercept: float

    @classmethod
    def restore(cls, data):
        body = cls(
            tuple(data["mean"]),
            tuple(data["scale"]),
            tuple(data["weight"]),
            float(data["intercept"]),
        )
        if (
            len(body.weight) not in (BASE, BASE + 2 * len(RUNS))
            or not len(body.mean) == len(body.weight) == len(body.scale)
            or min(body.scale) <= 0
            or not all(
                map(isfinite, (*body.mean, *body.scale, *body.weight, body.intercept))
            )
        ):
            raise ValueError("Invalid decision weights")
        return body

    def __call__(self, x):
        if len(x) != len(self.weight) or not all(map(isfinite, x)):
            raise ValueError("Invalid input")
        s = self.intercept + fsum(
            w * ((z - u) / r)
            for z, u, r, w in zip(x, self.mean, self.scale, self.weight, strict=True)
        )
        p = exp(-abs(s))
        return p / (1 + p) if s < 0 else 1 / (1 + p)


def decide(estimate):
    if not 0 <= estimate <= 1:
        raise ValueError("Expected a probability")
    return estimate > LIMIT


def compare(pair, x, reverse, peak):
    return dict(
        peak=float(peak),
        strength=pair["strength"](x[:BASE]),
        link=pair["link"](x),
        reverse=pair["link"](reverse),
        quotes=1.0,
        review=0.0,
    )
