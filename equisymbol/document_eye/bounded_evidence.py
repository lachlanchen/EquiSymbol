"""Bound the return from an unseen page with a distractor mixture.

A distractor can also carry evidence. Assign that event probability 1/16
and keep the reciprocal rank preference of the exhaustive comparator.
Lower log cost is better. All ties keep the earlier search result.
"""

import math
from . import evidence


def log_cost(rank, margin):
    """log(rank * (1 + 15 * exp(-margin))) without exponent overflow."""
    if (
        not isinstance(rank, int)
        or isinstance(rank, bool)
        or not 1 <= rank <= evidence.K
    ):
        raise ValueError("Expected a search rank from one to five")
    if not math.isfinite(margin):
        raise ValueError("Evidence margin must be finite")
    z = math.log(15.0) - margin
    return math.log(rank) + (max(z, 0.0) + math.log1p(math.exp(-abs(z))))


def decision(logits, available):
    """Choose among a growing prefix and say whether it suffices.

    The index starts at zero. The bound applies to the stored costs too.
    Every unseen rank j would have cost at least log(j), even if the
    nonnegative softplus rounded away entirely.
    """
    if (
        not isinstance(available, int)
        or isinstance(available, bool)
        or not 1 <= len(logits) <= available <= evidence.K
    ):
        raise ValueError("Expected a nonempty prefix of the available pages")
    values = [log_cost(j, evidence.contrast(row)) for j, row in enumerate(logits, 1)]
    first = min(range(len(values)), key=values.__getitem__)
    stop = len(values) == available or values[first] <= math.log(len(values) + 1)
    return first, stop
