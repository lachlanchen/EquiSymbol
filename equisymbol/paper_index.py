"""Document-local evidence search in a stream of anonymous marks.

Each row describes a bounded physical span. Parent-field identifiers are
used for deduplication only, never as learned embeddings. Missing pictures
keep their original addresses but have no features and cannot win.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
import math

import numpy as np

from .visual_terms import Terms

DIM = 2048
NAMES = (
    "bm25",
    "coverage",
    "weighted",
    "frequency",
    "best",
    "density",
    "distinct",
    "pairs",
    "pairs_idf",
    "triples",
    "triples_idf",
    "sequence",
    "coordination",
    "nearby",
    "first",
    "heading",
    "before",
    "after",
    "position",
    "last",
    "title",
    "abstract",
    "end",
    "log_marks",
    "log_words",
    "long",
    "unique",
    "numbers",
    "capitals",
    "punctuation",
    "spaces",
    "question_marks",
    "question_digits",
    "question_caps",
    "question_punct",
    "question_unique",
    "length_ratio",
    "document_length",
    "title_in_question",
    "novelty",
)


@lru_cache(maxsize=65536)
def bucket(prefix, data):
    # 12 uniformly scattered bits. Use eleven for address and one for sign.
    addr = int.from_bytes(blake2b(prefix + data, digest_size=2).digest(), "little")
    return addr % (DIM), 1.0 if addr & DIM else -1.0


def sketch(term):
    out = np.zeros(DIM, dtype=np.float64)
    if term is not None:
        for tag, counts, scale in ((b"w", term.counts, 1.0), (b"t", term.grams, 0.38)):
            for k, v in counts.items():
                i, s = bucket(tag, k)
                out[i] += scale * s * math.sqrt(v)
        out /= max(1.0e-12, float(np.linalg.norm(out)))
    return out.astype(np.float32)


def ratio(a, b):
    return a / b if b else 0.0


def inverse(rows, field):
    df = Counter()
    for r in rows:
        df.update(getattr(r, field).keys())
    return {k: math.log((1 + len(rows)) / (v + 0.5)) for k, v in df.items()}


def hits(q, weights, floor):
    mass = [(k, weights.get(k, floor)) for k in q]
    total = sum(w for k, w in mass)

    def common(doc):
        count = 0
        weight = 0.0
        for k, w in mass:
            if k in doc:
                count += 1
                weight += w
        return ratio(count, len(mass)), ratio(weight, total)

    return common


def neighbors(query, doc):
    """Longest contiguous word-image run and closest group of different matches."""
    locations = {}
    for i, k in enumerate(query.words):
        locations.setdefault(k, []).append(i)
    last = {}
    best = 0
    close = 0
    recent = {}
    first = len(doc.words)
    for j, w in enumerate(doc.words):
        if w not in locations:
            last = {}
            continue
        first = min(first, j)
        row = {i: 1 + last.get(i - 1, 0) for i in locations[w]}
        best = max(best, *row.values())
        last = row
        recent[w] = j
        close = max(close, sum(j - start <= 11 for start in recent.values()))
    return (
        ratio(best, query.n),
        ratio(close, len(locations)),
        1.0 - ratio(first, doc.n) if doc.n else 0.0,
    )


def _log(n):
    return math.log1p(n) / 7


@dataclass(frozen=True)
class Candidate:
    field: int
    location: int
    score: float


def rank(scores, fields, valid, limit=5):
    scores = np.asarray(scores)
    if (
        scores.ndim != 1
        or len(scores) != len(fields)
        or len(scores) != len(valid)
        or not np.isfinite(scores).all()
        or not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
    ):
        raise ValueError("Invalid candidate vector")
    seen = set()
    items = []
    for i in np.argsort(-scores, kind="stable"):
        k = int(fields[i])
        if valid[i] and k not in seen:
            seen.add(k)
            items.append(Candidate(k, int(i), float(scores[i])))
            if len(items) == limit:
                break
    return tuple(items)


class Index:
    def __init__(self, fields, terms):
        self.fields = tuple(fields)
        self.pages = tuple(terms)
        if not self.fields or len(self.fields) != len(self.pages):
            raise ValueError("One source field per segment required")
        if any(not isinstance(f, int) or isinstance(f, bool) or f < 0 for f in fields):
            raise ValueError("Use nonnegative field addresses")
        if sorted(self.fields) != list(self.fields):
            raise ValueError("Order the paragraphs as printed")
        active = [z for z in self.pages if z is not None]
        if any(not isinstance(z, Terms) for z in active):
            raise ValueError("Use visual measurements")
        self.valid = np.asarray([v is not None for v in terms])
        self.average = sum(z.n for z in active) / max(1, len(active)) or 1.0
        self.idf = inverse(active, "counts")
        self.idf_pair = inverse(active, "pairs")
        self.idf_gram = inverse(active, "grams")
        self.floor = math.log(2 * (len(active) + 1))
        self.vectors = np.stack([sketch(z) for z in terms])
        self.position = np.asarray(self.fields)
        self.heading = []
        last = -1
        for i, z in enumerate(self.pages):
            self.heading.append(last)
            if z is not None and 1 <= z.n <= 9 and z.marks <= 96:
                last = i

    def compare(self, q):
        features = np.zeros((len(self.pages), len(NAMES)), np.float32)
        if q is None:
            return features
        if not isinstance(q, Terms):
            raise ValueError("Use visual measurements")
        ws = hits(q.counts, self.idf, self.floor)
        ps = hits(q.pairs, self.idf_pair, self.floor)
        gs = hits(q.grams, self.idf_gram, self.floor)
        matches = [ws(z.counts) if z is not None else (0.0, 0.0) for z in self.pages]

        def support(i):
            return matches[i][1] if 0 <= i < len(matches) else 0.0

        title = self.pages[0]
        novelty = {
            w: self.idf.get(w, self.floor)
            for w in q.counts
            if not title or w not in title.counts
        }
        for i, z in enumerate(self.pages):
            if z is None:
                continue
            k = 1.2 * (0.25 + 0.75 * z.n / self.average)
            total = best = score = novel = 0.0
            for w, count in q.counts.items():
                if f := z.counts.get(w, 0):
                    weight = self.idf[w]
                    score += count * weight * (2.2 * f) / (f + k)
                    total += f
                    best = max(best, weight)
                    novel += novelty.get(w, 0.0)
            shared, idf = matches[i]
            seq, nearby, first = neighbors(q, z)
            a = self.fields[i] / max(1, self.fields[-1])
            features[i] = (
                score,
                shared,
                idf,
                _log(total),
                best / self.floor,
                ratio(total, z.n),
                shared * len(q.counts) / max(1, len(z.counts)),
                *ps(z.pairs),
                *gs(z.grams),
                seq,
                shared * idf,
                nearby,
                first,
                support(self.heading[i]),
                support(i - 1),
                support(i + 1),
                a,
                1.0 - a,
                float(self.fields[i] == 0),
                float(self.fields[i] == 1),
                float(a > 0.85),
                _log(z.marks),
                _log(z.n),
                float(z.marks > 160),
                ratio(len(z.counts), z.n),
                z.numbers / z.marks,
                z.capitals / z.marks,
                z.punctuation / z.marks,
                z.spaces / z.marks,
                _log(q.marks),
                q.numbers / q.marks,
                q.capitals / q.marks,
                q.punctuation / q.marks,
                ratio(len(q.counts), q.n),
                min(z.n / (1 + q.n), 10.0) / 10,
                _log(len(self.fields)),
                support(0),
                ratio(novel, sum(novelty.values())),
            )
        return features

    def bm25(self, q):
        if q is None:
            return ()
        return rank(self.compare(q)[:, 0], self.fields, self.valid)
