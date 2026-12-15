"""Local order-preserving pairing for differently cut versions of a printed line.

Coordinates are integers along the original reading axis. Every returned
record is a pair of half-open groups. Missing outer material remains on the
ordinary page. It is never inserted as a training target with an invented mate.
"""

from .correspondence import widths, axis


def boundaries(a, b):
    """Return all mutual quarter-cell matches, even if the exterior is incomplete."""
    x, y = widths(a), widths(b)
    i = j = 0
    while i < len(x) and j < len(y):
        if 4 * abs(a[i] - b[j]) <= min(x[i], y[j]):
            yield i, j
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1


def interior(a, b):
    last = None
    for u, v in boundaries(a, b):
        if last is not None:
            yield (last[0], u), (last[1], v)
        last = (u, v)


def overlap(a, b, c, d):
    return 5 * (min(b, d) - max(a, c)) >= 3 * (max(b, d) - min(a, c))


def matches(a, b):
    """Unique maximum-cardinality set of one-to-one matches above the threshold."""
    widths(a)
    widths(b)
    i = j = 0
    while i < len(a) - 1 and j < len(b) - 1:
        if overlap(a[i], a[i + 1], b[j], b[j + 1]):
            yield i, j
        x, y = a[i + 1], b[j + 1]
        if x <= y:
            i += 1
        if y <= x:
            j += 1


def local(a, b):
    """Keep all matched individual cells and, where possible, pair each residual run."""
    if not a or not b:
        return

    def gap(i, j, u, v):
        if u > i and v > j and overlap(a[i], a[u], b[j], b[v]):
            yield (i, u), (j, v)

    i = j = 0
    for u, v in matches(a, b):
        yield from gap(i, j, u, v)
        yield (u, u + 1), (v, v + 1)
        i, j = u + 1, v + 1
    yield from gap(i, j, len(a) - 1, len(b) - 1)


def fragments(first, second, vertical, method="local"):
    if method not in ("local", "interior"):
        raise ValueError("Choose local or interior correspondence")
    left, right = axis(first, vertical), axis(second, vertical)
    return tuple((local if method == "local" else interior)(left, right))


def paired(layout, *, limit=959, method="local"):
    """Cut the photographs into anonymous paired chunks. Never bridge a gap within a band."""
    from ..stream_folio import Folio

    if not 1 <= limit <= 959:
        raise ValueError("Choose a limit from 1 to 959")
    layout.check()
    x, y, m = [], [], []
    for band in layout.bands:
        pairs = fragments(*band, layout.vertical, method)
        last = (0, 0)
        for (i, u), (j, v) in pairs:
            if max(u - i, v - j) > limit:
                raise ValueError("One matched group exceeds the lesson size")
            if x and (max(len(x) + u - i, len(y) + v - j) > limit or last != (i, j)):
                yield Folio(tuple(x)), Folio(tuple(y)), tuple(m)
                x, y, m = [], [], []
            x.extend(layout.crop(r) for r in band[0][i:u])
            y.extend(layout.crop(r) for r in band[1][j:v])
            m.append((len(x), len(y)))
            last = (u, v)
        if last != (len(band[0]), len(band[1])) and x:
            yield Folio(tuple(x)), Folio(tuple(y)), tuple(m)
            x, y, m = [], [], []
    if x:
        yield Folio(tuple(x)), Folio(tuple(y)), tuple(m)
