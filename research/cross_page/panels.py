"""Physical source projection for all three evaluations. No answer access."""

from dataclasses import dataclass
from itertools import groupby
import numpy as np

from research.reading_navigation import passages
from . import study as s
from .study import c

ARMS = ("chosen", "raw", "certain", "overlap", "exchange", "navigate")


@dataclass(frozen=True)
class Request:
    panel: str
    i: int
    uid: str
    question: str
    other: str
    pages: list
    reference: int | None = None

    def __post_init__(self):
        assert (
            self.pages and self.other != self.question and self.question and self.other
        )
        assert all(
            0 < len(p) and len(p) + max(len(self.question), len(self.other)) <= 509
            for p in self.pages
        )

    def receipt(self):
        return dict(panel=self.panel, i=self.i, uid=self.uid, n=len(self.pages))

    def navigation(self):
        lines = []
        locations = []
        for i, p in enumerate(self.pages):
            if self.reference is None:
                assert 0 < len(p) <= 224
                parts = [(0, p)]
            else:
                parts = list(passages.pieces(p))
            assert parts
            for j, line in parts:
                assert p[j : j + len(line)] == line
                lines.append(line)
                locations.append([i, j])
        assert self.reference is not None or lines == self.pages
        return lines, locations

    def source(self, k):
        p = self.pages[k["page"]]
        assert 0 <= k["page"] < len(self.pages) and 0 <= k["start"] < k["end"] <= len(p)
        return p[k["start"] : k["end"]]


class Corpus:
    def __init__(self, pin):
        d = self.receipt = s.read("reserve", pin)
        self.tiles = np.load(s.file(d, "images.npy"), allow_pickle=False)
        self.marks = [b"", *map(bytes, self.tiles)]
        assert len(set(self.marks)) == len(self.marks) == 1 + d["images"]
        self.sources = list(s.rows(d, "sources.gz"))
        self.bundles = list(s.rows(d, "groups.gz"))
        self.items = []
        for key, data in groupby(self.sources, key=lambda q: q["panel"]):
            group = list(data)
            assert len(group) == d["panels"][key]["n"]
            for i, r in enumerate(group):
                assert r["i"] == i
                self.items.append(
                    Request(
                        key, i, r["id"], r["q"], group[r["donor"]]["q"], r["windows"]
                    )
                )
        index = self.bundles
        assert len(index) == 96
        for i, source in enumerate(index):
            ids = source["group"]
            assert source["index"] == i and len(set(ids)) == len(ids) == 8 and i in ids
            pages = [index[k]["page"] for k in ids]
            for j in range(2):
                self.items.append(
                    Request(
                        "library",
                        2 * i + j,
                        source["identities"][j],
                        source["q"][j],
                        source["q"][1 - j],
                        pages,
                        ids.index(i),
                    )
                )
        assert len(self.items) == len(self.sources) + 192

    def ink(self, line):
        assert line and "\0" not in line
        return b"".join(self.marks[ord(k)] for k in line)

    def confirmation(self, q):
        row = q.receipt()
        row["prompt"] = c.digest(self.ink(q.question))
        row["exchanged"] = c.digest(self.ink(q.other))
        row["pages"] = [c.digest(self.ink(p)) for p in q.pages]
        return row
