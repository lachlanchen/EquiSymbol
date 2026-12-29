"""All addresses below index *physical* silhouettes. There is no text vocabulary."""

from functools import lru_cache
import numpy as np

from research.reading_on import origin as ink
from .study import c, o, R, W

SOURCES = [R / "passages.py", o.R / "origin.py", ink.FONT]


def grammar(row):
    q = row["question"].strip()
    if (
        row["question_type"] in ("DESCRIPTION", "ENTITY")
        and 3 <= len(q) <= 80
        and ink.normalized(q)
    ):
        return q


def pieces(line):
    for start in range(0, len(line), 160):
        h = line[start : start + 224]
        if len(h) < 12:
            break
        if "\0" not in h:
            yield start, h
        if start + 224 >= len(line):
            break


def windows(row, marks, stats):
    found = {}
    for d, doc in enumerate(row["documents"]):
        for i, line in enumerate(doc["paragraphs"]):
            if len(line) < 12:
                continue
            raw = marks.print(line)
            for k, h in pieces(raw):
                stats["printable"] += 1
                if h not in found:
                    found[h] = (d, i, k)
                else:
                    stats["duplicates"] += 1
    return found


def aligned(p):
    return (p[i : i + 32] for i in range(0, len(p) - 31, 32))


def contains(p, anchors):
    return any(p[i : i + 32] in anchors for i in range(len(p) - 31))


def overlap(q):
    chars = set(q)
    big = {q[i : i + 2] for i in range(len(q) - 1)}

    def score(p):
        return (
            len(chars.intersection(p))
            + 3 * len(big.intersection(p[j : j + 2] for j in range(len(p) - 1)))
        ) / (12 + len(p)) ** 0.26

    return score


def array(meta, key):
    return np.load(o.file(meta, key + ".npy"), allow_pickle=False)


class Marks:
    """In-memory string operations over bijective local handles, zero for missing."""

    def __init__(self, tiles):
        assert tiles.dtype == np.uint8 and tiles.shape[1:] == (128,)
        self.ids = {bytes(u): chr(j + 1) for j, u in enumerate(tiles)}
        assert len(self.ids) == len(tiles)

    def known(self, raw):
        return self.ids.setdefault(raw, chr(len(self.ids) + 1))

    @lru_cache(32768)
    def mark(self, ch):
        try:
            b = ink.bitmap(ch)
        except ValueError:
            return "\x00"
        return self.known(b)

    def print(self, line):
        return "".join(map(self.mark, line))

    def physical(self, raw):
        return "".join(self.known(x) for x in ink.frames(raw))

    def matrix(self):
        assert len(self.ids) < 0xD800
        return np.frombuffer(b"".join(self.ids), np.uint8).reshape(-1, 128)


def previous(roster, questions, passages):
    """Look up every previously fitted question and passage against candidate pages."""
    queries = set(questions)
    texts = set(passages)
    signatures = set(key for p in texts for key in aligned(p))
    matched_q = set()
    literal = set()
    common = set()
    raw = array(roster, "values")
    table = array(roster, "rows")
    assert 0 < raw.min() <= raw.max() < 0xD800 and raw.max() <= roster["bank"]
    stream = raw.astype("<u2", copy=False).tobytes().decode("utf-16le")
    assert len(stream) == len(raw)
    for start, n, m, *_ in table.tolist():
        i = start + m
        q = stream[start:i]
        p = stream[i : i + n]
        if q in queries:
            matched_q.add(q)
        if p in texts:
            literal.add(p)
        common.update(k for j in range(n - 31) if (k := p[j : j + 32]) in signatures)
    address = {p for p in texts if p in literal or any(k in common for k in aligned(p))}
    return (
        matched_q,
        address,
        dict(
            training=len(table),
            tested=len(texts),
            asked=len(queries),
            anchor_hits=len(common),
            literal_hits=len(literal),
            question_hits=len(matched_q),
            any_source_hits=len(address),
        ),
    )


def matches(items, panel):
    return [r for r in items if r["panel"] == panel]


def manifest(files, key, matrix):
    files[key] = c.install(W / key, lambda f: np.save(f, matrix, allow_pickle=False))
