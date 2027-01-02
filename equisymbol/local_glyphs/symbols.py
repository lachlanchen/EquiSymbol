"""Find groups of marks whose names are local to one message.

The spellings specify possible source addresses. The policy may use any, all
or none of the addresses in an arbitrary order. Escaped percent signs stay
on the ordinary channel. A drawing is one object, irrespective of its size.
"""

from dataclasses import dataclass
import re

CAP = 8
FIELD = re.compile(
    r"""%%|%(?:\([A-Za-z_][\w.-]{0,39}\)|[1-9][0-9]?\$)?"""
    r"""[-+#0']{0,4}(?:\*|[0-9]{1,4})?(?:\.(?:\*|[0-9]{0,4}))?(?:hh|ll|[hljztL])?[diouxXfFeEgGaAcCspnruS]"""
    r"""|%[1-9][0-9]?(?![\d$])|[{](?:[A-Za-z_][\w.-]{0,39}|\d{0,3})[}]""",
    flags=re.ASCII,
)
OPAQUE = "\ufffc"


def fields(text):
    return [
        (m.start(), m.end(), m.group(0))
        for m in FIELD.finditer(text)
        if m.group(0) != "%%"
    ]


def names(text):
    return [item[2] for item in fields(text)]


@dataclass(frozen=True)
class Boundary:
    start: int
    end: int
    local: int


def resolve(identities):
    """Return the equality pattern, the first addresses and the local inventory."""
    seen = {}
    first = []
    order = []
    for key in identities:
        if key not in seen:
            if len(seen) == CAP:
                raise ValueError("Use at most eight distinct local shapes in a message")
            first.append(len(order))
            seen[key] = len(seen)
        order.append(seen[key])
    return tuple(order), tuple(first), tuple(seen)


def localize(text, unknown=()):
    """Unknown identities are actual immutable pixel values in visual order."""
    if len(unknown) != text.count(OPAQUE):
        raise ValueError("Supply one physical identity per unnamed sign")
    items = [(i, j, ("field", w)) for i, j, w in fields(text)]
    positions = [n for n, c in enumerate(text) if c == OPAQUE]
    items.extend(
        (i, i + 1, ("glyph", x)) for i, x in zip(positions, unknown, strict=True)
    )
    items.sort()
    order, first, inventory = resolve(k for a, b, k in items)
    ranges = tuple(
        Boundary(i, j, rank) for rank, (i, j, _) in zip(order, items, strict=True)
    )
    return ranges, tuple(ranges[k] for k in first), inventory
