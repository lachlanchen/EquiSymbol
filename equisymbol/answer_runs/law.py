"""A deterministic recognizer for all prefixes of all page intervals.

Positions refer to original paired cells. Two occurrences of a spelling
contribute one legal action and may license different continuations.
"""

import numpy as np


class Page:
    def __init__(self, paths, indices, page, limit=16, *, barrier=None):
        self.page = tuple(page)
        self.paths = paths
        if not self.page or paths[0] or limit < 1:
            raise ValueError("Expected a nonempty page and an end action")
        self.offers = []
        for i in range(len(self.page)):
            valid = []
            for n in range(1, min(len(self.page) - i, limit) + 1):
                if barrier is not None and self.page[i + n - 1] == barrier:
                    break
                k = indices.get(self.page[i : i + n])
                if k:
                    valid.append(k)
            if self.page[i] != barrier and (not valid or len(paths[valid[0]]) != 1):
                raise ValueError("All cells require single-glyph actions")
            self.offers.append(tuple(valid))
        self.offers.append(())
        self.root = np.asarray(sorted({0}.union(*self.offers)), dtype=np.intp)

    def cursor(self):
        return Cursor(self)


class Cursor:
    def __init__(self, document):
        self.document = document
        self.live = list(range(len(document.page)))
        self.width = 0
        self.closed = False

    def options(self):
        if self.closed:
            raise ValueError("Already stopped")
        if not self.width:
            return self.document.root
        return np.asarray(
            sorted({0}.union(*(self.document.offers[j] for j in self.live))),
            dtype=np.intp,
        )

    def advance(self, action):
        if self.closed:
            raise ValueError("Already stopped")
        if action == 0:
            self.closed = True
            return
        if not 0 < action < len(self.document.paths):
            raise ValueError("Out of range")
        n = len(self.document.paths[action])
        live = [j + n for j in self.live if action in self.document.offers[j]]
        if not live:
            raise ValueError("The reply would leave the page")
        self.width += n
        self.live = live

    def intervals(self):
        if not self.width:
            return []
        return [(j - self.width, j) for j in self.live]
