"""What a closed score box guarantees about visible ink and exact source addresses."""

from dataclasses import dataclass
from math import isfinite

from ..stream_folio import Folio


@dataclass(frozen=True)
class Margin:
    position: int
    rival: int | None
    different: int | None

    @property
    def fixed_ink(self):
        return self.different is None

    @property
    def fixed_address(self):
        return self.rival is None


def certificate(page, lower, upper):
    """Return the lower winner and attainable witnesses against address and ink.

    Page is a Folio. Omit ineligible items before calling, retaining source
    order. Use independent closed intervals on the logits, not probabilities.
    A rival can be made to win by raising just it from lower to upper.
    """
    if not isinstance(page, Folio) or not len(page):
        raise ValueError("A visible source is required")
    lo, hi = tuple(lower), tuple(upper)
    if len(lo) != len(page) or len(hi) != len(page):
        raise ValueError("One closed score interval per glyph is required")

    def ok(x):
        return (isinstance(x, int) and not isinstance(x, bool)) or (isinstance(x, float) and isfinite(x))

    if not all(ok(v) and ok(w) and v <= w for v, w in zip(lo, hi, strict=True)):
        raise ValueError("Use finite score bounds in ascending order")
    a = max(range(len(lo)), key=lo.__getitem__)
    ref = page.cells[a].anonymous()
    rival = other = None
    for i, value in enumerate(hi):
        if i != a and (value > lo[a] or (value == lo[a] and i < a)):
            if rival is None:
                rival = i
            if page.cells[i].anonymous() != ref:
                other = i
                break
    return Margin(a, rival, other)
