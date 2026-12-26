"""Conditional likelihoods of anonymous glyph requests on a page.

Background draws and copying paths generate observations in a common alphabet.
Length is given. Rank penalties are applied only after evaluating each likelihood.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np

from .compact_runs import Runs

DEPTH = 4
MAX_RUN = 8
COPY = 1 / 32


def symbols(row):
    row = tuple(row)
    if not all(isinstance(k, bytes) and len(k) == 32 for k in row):
        raise TypeError("Each mark requires its anonymous 32-byte image digest")
    return row


def competition(visual):
    values = list(visual)
    if not values or any(
        not isinstance(k, Integral) or isinstance(k, bool) for k in values
    ):
        raise ValueError("Use the integer scores of all pages")
    pos = {v: i + 1 for i, v in reversed(list(enumerate(sorted(values, reverse=True))))}
    return np.asarray([pos[v] for v in values], dtype=np.int64)


class Language:
    """Train on glyph sequences only. Zero in the archive is padding."""

    def __init__(self, alphabet, counts):
        self.alphabet = alphabet
        self.counts = counts
        if () not in counts or not alphabet:
            raise ValueError("No training glyphs")

    @classmethod
    def fit(cls, questions):
        index = {}
        counts = Counter()
        for q in questions:
            history = ()
            for z in symbols(q):
                code = index.setdefault(z, len(index) + 1)
                suffix = history + (code,)
                counts[()] += 1
                for i in range(len(suffix)):
                    counts[suffix[i:]] += 1
                history = suffix[-DEPTH:]
        return cls(index, dict(counts))

    def dump(self, stream):
        if max(self.counts.values()) >= 2**32:
            raise OverflowError("A count needs more than 32 bits")
        vocab = np.frombuffer(b"".join(self.alphabet), dtype=np.uint8).reshape(-1, 32)
        data = np.zeros((len(self.counts), DEPTH + 2), dtype="<u4")
        for i, (k, n) in enumerate(self.counts.items()):
            data[i, : len(k)] = k
            data[i, -1] = n
        np.savez_compressed(stream, alphabet=vocab, data=data)

    @classmethod
    def load(cls, stream):
        with np.load(stream, allow_pickle=False) as raw:
            d = raw["data"]
            table = raw["alphabet"]
        if (
            table.ndim != 2
            or table.dtype != np.uint8
            or table.shape[1] != 32
            or d.ndim != 2
            or d.shape[1] != DEPTH + 2
            or d.dtype != np.dtype("<u4")
            or d[:, :-1].max(initial=0) > len(table)
            or not np.all(d[:, -1])
        ):
            raise ValueError("Inconsistent shape table")
        mapping = {bytes(k): i + 1 for i, k in enumerate(table)}
        counts = {}
        for row in d:
            tokens = list(map(int, row[:-1]))
            width = next((n for n, v in enumerate(tokens) if v == 0), len(tokens))
            if any(tokens[width:]):
                raise ValueError("A prefix cannot contain padding")
            counts[tuple(tokens[:width])] = int(row[-1])
        if len(mapping) != len(table) or len(counts) != len(d):
            raise ValueError("Repeated key")
        model = cls(mapping, counts)
        if sum(counts.get((j,), 0) for j in mapping.values()) != counts[()]:
            raise ValueError("Inconsistent unigram totals")
        return model

    def log_history(self, query, classes, *, context=True):
        """Exclusive prefix logs in base two, including the empty prefix.

        A matched context at the end of a training question has no next mark.
        Its occurrence contributes only to the shorter prediction that ended there.
        """
        if classes < len(self.alphabet) + 1:
            raise ValueError("Missing an escape class")
        counts = self.counts
        prev = ()
        bits = [0.0]
        for x in symbols(query):
            j = self.alphabet.get(x, 0)
            b = (counts.get((j,), 0) + 0.5) / (counts[()] + 0.5 * classes)
            if context:
                for k in range(1, len(prev) + 1):
                    history = prev[-k:]
                    weight = self.support.get(history, 0)
                    if not weight:
                        break
                    b = (counts.get(history + (j,), 0) + 4 * b) / (weight + 4)
            prev = (prev + (j,))[-DEPTH:]
            bits.append(bits[-1] + float(np.log2(b)))
        return np.array(bits)

    @property
    def support(self):
        if not hasattr(self, "_outgoing"):
            counts = Counter()
            for gram, n in self.counts.items():
                if len(gram) > 1:
                    counts[gram[:-1]] += n
            self._outgoing = dict(counts)
        return self._outgoing


@dataclass(frozen=True)
class Result:
    scores: tuple[float, ...]
    winner: int
    bits_saved: float
    margin: float
    contributions: tuple

    def record(self):
        return dict(
            scores=self.scores,
            winner=self.winner,
            bits_saved=self.bits_saved,
            margin=self.margin,
            contributions=self.contributions,
        )


class Volume:
    def __init__(self, language, pages):
        self.pages = tuple(symbols(row) for row in pages)
        if not self.pages:
            raise ValueError("Need at least one page")
        self.language = language
        self.runs = Runs(self.pages)
        self.n = len(self.pages)
        self.classes = 1 + len(set(language.alphabet).union(self.runs.dictionary))
        self.lengths = np.array([len(row) for row in self.pages], dtype=np.int64)
        self.owners = self.runs.starts.searchsorted(self.runs.offsets, side="right") - 1
        self.owners.setflags(write=False)

    def occurrences(self, q, size):
        """Counts distinguish overlapping starts. Compute once for each substring."""
        found = {}
        hits = []
        for i in range(len(q)):
            options = []
            for j in range(i + 1, min(len(q), i + size) + 1):
                run = q[i:j]
                if run not in found:
                    a, b = self.runs.interval(run)
                    found[run] = (a, b, np.bincount(self.owners[a:b], minlength=self.n))
                a, b, counts = found[run]
                if a >= b:
                    break
                options.append((a, b, counts))
            hits.append(options)
        return hits

    def scores(self, query, *, context=True, size=MAX_RUN):
        """Sum over all valid segmentations and all matching addresses in log space."""
        if size not in (1, MAX_RUN):
            raise ValueError("Use single marks or runs")
        q = symbols(query)
        n = len(q)
        hit = self.occurrences(q, size)
        log = self.language.log_history(q, self.classes, context=context)
        weight = COPY / size
        ordinary = [
            np.log2(1 - weight * np.minimum(self.lengths, i)) for i in range(size + 1)
        ]
        normalisers = [None] + [
            np.log2(weight / np.maximum(self.lengths + 1 - k, 1))
            for k in range(1, size + 1)
        ]
        sums = np.zeros((n + 1, self.n))
        for i in range(n - 1, -1, -1):
            row = sums[i]
            row[:] = sums[i + 1] + ordinary[min(n - i, size)]
            for k, (_, _, count) in enumerate(hit[i], 1):
                # count=0 supplies the additive zero in the log domain.
                logcount = np.full(self.n, -np.inf)
                np.log2(count.astype(float), out=logcount, where=count > 0)
                add = sums[i + k] + normalisers[k] + logcount + (log[i] - log[i + k])
                np.logaddexp2(row, add, out=row)
        if not np.isfinite(sums[0]).all():
            raise ArithmeticError("Nonfinite question score")
        return sums, hit, log

    def predict(self, query, visual, *, context=True, size=MAX_RUN, image=True):
        prior = competition(visual)
        if prior.size != self.n:
            raise ValueError("One visual score per page")
        q = symbols(query)
        table, hit, log = self.scores(q, context=context, size=size)
        values = table[0].copy()
        if image:
            values -= 2 * np.log2(prior)
        i = int(np.argmax(values))
        margin = float(values[i] - np.partition(values, -2)[-2]) if self.n > 1 else 0.0
        if not isfinite(margin):
            raise ArithmeticError("Nonfinite gap")
        # The best marginal copying event at each boundary, with all other
        # events retained in its conditioning probability. Endpoints are exclusive.
        trace = []
        mass = np.zeros(len(q) + 1)
        mass[0] = 1.0
        weight = COPY / size
        for a, choices in enumerate(hit):
            ordinary = 1 - weight * min(size, len(q) - a, len(self.pages[i]))
            f = mass[a] * ordinary * np.exp2(table[a + 1, i] - table[a, i])
            mass[a + 1] += f
            p, top = 0.0, None
            for k, (lft, rgt, counts) in enumerate(choices, 1):
                if not counts[i]:
                    continue
                b = a + k
                slope = weight * counts[i] / (len(self.pages[i]) - k + 1)
                v = mass[a] * np.exp2(
                    np.log2(slope) + table[b, i] - table[a, i] + log[a] - log[b]
                )
                mass[b] += v
                if v > p:
                    p = float(v)
                    pos = self.runs.offsets[lft:rgt][self.owners[lft:rgt] == i]
                    first = int(pos.min() - self.runs.starts[i])
                    assert self.pages[i][first : first + k] == q[a:b]
                    top = (a, b, first, int(counts[i]), p)
            if top is not None:
                trace.append(top)
        if abs(mass[-1] - 1.0) > 1e-8:
            raise ArithmeticError("Inconsistent posterior flow")
        return Result(
            tuple(map(float, values)), i, float(table[0, i]), margin, tuple(trace)
        )
