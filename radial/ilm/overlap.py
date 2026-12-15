"""Find the longest shared run starting at every glyph in two streams.

A suffix automaton of the reversed question gives both sets of lengths with
one scan of the candidate and two passes over suffix links. Its alphabet
consists of opaque equality keys. It stores no training corpus or transcript.
"""

from __future__ import annotations

from collections.abc import Sequence
from ..stream_folio import Glyph


def key(g: Glyph):
    if not isinstance(g, Glyph):
        raise TypeError("Expected a glyph")
    return (g.width, g.height, g.rgba)


class Index:
    """Build once per question. Each scan costs O(len(question) + len(candidate))."""

    __slots__ = ("next", "size", "link", "order", "states")

    def __init__(self, question: Sequence):
        children = [{}]
        size = [0]
        link = [-1]
        states = []
        previous = 0

        for x in reversed(question):
            p = previous
            cur = len(size)
            size.append(size[previous] + 1)
            states.append(cur)
            children.append({})
            link.append(0)
            while p >= 0 and x not in children[p]:
                children[p][x] = cur
                p = link[p]
            if p >= 0:
                other = children[p][x]
                if size[p] + 1 == size[other]:
                    link[cur] = other
                else:
                    clone = len(size)
                    size.append(size[p] + 1)
                    children.append(children[other].copy())
                    link.append(link[other])
                    while p >= 0 and children[p].get(x) == other:
                        children[p][x] = clone
                        p = link[p]
                    link[other] = clone
                    link[cur] = clone
            previous = cur
        buckets = [[] for _ in range(len(states) + 1)]
        for j in range(1, len(size)):
            buckets[size[j]].append(j)
        self.next = children
        self.size = size
        self.link = link
        self.order = tuple(j for bucket in buckets for j in bucket)
        self.states = states[::-1]

    def runs(self, candidate: Sequence):
        """Return question-start and candidate-start lengths, in original order."""
        children, size, link = self.next, self.size, self.link
        top = [0] * len(size)
        seen = [0] * len(candidate)
        state = span = 0
        for i in range(len(candidate) - 1, -1, -1):
            x = candidate[i]
            while state and x not in children[state]:
                state = link[state]
                span = size[state]
            if x in children[state]:
                state = children[state][x]
                span += 1
                if top[state] < span:
                    top[state] = span
                seen[i] = span
            else:
                span = 0

        # All suffixes of a matched run also occur. A shorter run that
        # ends at the same point may be represented by a strict ancestor.
        for j in reversed(self.order):
            k = link[j]
            if top[k] < top[j]:
                top[k] = min(size[k], top[j])
        for j in self.order:
            if top[j] < top[link[j]]:
                top[j] = top[link[j]]
        return [top[k] for k in self.states], seen
