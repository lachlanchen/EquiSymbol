"""A plurality can only return an unmodified strip. It cannot invent a number."""

from collections import Counter
from fractions import Fraction
import re

SLOTS = 9
FIELD = re.compile(
    r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
)


def label(output):
    """Read just the signed decimal field after the bar. Do not evaluate the work."""
    if not output or output.get("stop") != "eos":
        return None
    text = output["text"]
    if text.count("|") != 1:
        return None
    field = text.split("|")[1].strip(" ")
    if not FIELD.fullmatch(field):
        return None
    return Fraction(field.replace(",", ""))


def prefix(values, size):
    """Earliest winner of the current prefix and whether it is irrevocable.

    None is an abstention. A prior rival wins an exact tie. Any fresh rival
    loses it. The fallback with an entirely invalid ballot is the first path.
    """
    if not 0 < len(values) <= size:
        raise ValueError("Expected a nonempty prefix of the ballot")
    votes = Counter(x for x in values if x is not None)
    left = size - len(values)
    if not votes:
        return 0, left == 0
    win = max(votes, key=votes.get)
    position = values.index(win)
    # A new label can receive every remaining vote.
    locked = votes[win] >= left
    for other, n in votes.items():
        if other != win:
            locked &= votes[win] >= n + left + int(values.index(other) < position)
    return position, locked


def choose(paths):
    if len(paths) != SLOTS:
        raise ValueError("Expected one initial and eight additional strips")
    values = [label(p) for p in paths]
    for k in range(1, SLOTS + 1):
        i, fixed = prefix(values[:k], SLOTS)
        if fixed:
            break
    assert i == prefix(values, SLOTS)[0]
    return dict(
        index=i,
        prefix=k,
        valid=sum(x is not None for x in values),
        support=values.count(values[i]) if values[i] is not None else 0,
        unique=len(set(values) - {None}),
    )
