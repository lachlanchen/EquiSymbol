"""How many visible decisions are necessary if every available route is positive?"""

from __future__ import annotations
from equisymbol.glyph_composition import STEPS, WINDOW


def minimum_parts(source, literals, target):
    """Longest prefixes in a suffix automaton, with single-literal fallback.

    The available strings are closed under nonempty suffixes. If the greedy
    boundary lies inside a feasible later strip, its remaining suffix is a
    legal next strip. Thus greedy reaches at least as far after every step.
    """
    follow = [{}]
    suffix = [-1]
    length = [0]
    end = 0
    for c in source:
        p = end
        end = len(follow)
        follow.append({})
        length.append(length[p] + 1)
        suffix.append(0)
        while p >= 0 and c not in follow[p]:
            follow[p][c] = end
            p = suffix[p]
        if p < 0:
            continue
        q = follow[p][c]
        if length[p] + 1 == length[q]:
            suffix[end] = q
            continue
        clone = len(follow)
        follow.append(follow[q].copy())
        length.append(length[p] + 1)
        suffix.append(suffix[q])
        while p >= 0 and follow[p].get(c) == q:
            follow[p][c] = clone
            p = suffix[p]
        suffix[q] = suffix[end] = clone
    start = 0
    pieces = 0
    while start < len(target):
        p = 0
        k = start
        while k < len(target) and (v := follow[p].get(target[k])) is not None:
            p = v
            k += 1
        if k == start:
            if target[k] not in literals:
                return None
            k += 1
        pieces += 1
        start = k
    return pieces


def possible(original, literals, answer):
    parts = minimum_parts(original, literals, answer)
    options = set(original).union(literals)
    missing = sum(v not in options for v in answer)
    assert (parts is None) == (missing > 0)
    allowed = (
        0 < len(original) <= WINDOW and len(answer) <= WINDOW and parts is not None and parts < STEPS
    )
    return dict(minimum=parts, expressible=allowed, missing=missing)
