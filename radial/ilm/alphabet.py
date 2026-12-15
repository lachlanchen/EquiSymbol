"""Address an open alphabet by pictures. Existing images and their locations stay authoritative."""

from __future__ import annotations

from dataclasses import dataclass
from math import isnan
from numbers import Real

import numpy as np
import torch

from .impressions import mask, SIDE
from .language import Tape, Lens
from .mark_encoder import DIM
from .quotation import quote

SCALE = 127
SQUARED = SCALE**2


def _encoded(t, compact):
    if t.ndim != 2 or t.shape[1] != DIM or not bool(torch.isfinite(t).all()):
        raise ValueError("Invalid impression vectors")
    if not compact:
        return t.float()
    return (t.float().clamp(-1, 1) * SCALE).round().to(torch.int8)


def _unit(score, compact):
    return score / SQUARED if compact else score


def _batch(n):
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 2048:
        raise ValueError("Use a batch size between 1 and 2048")
    return n


@dataclass(frozen=True)
class Gate:
    """Both dot product and margin must strictly exceed these cutoffs."""

    score: float
    margin: float

    def __post_init__(self):
        for v in (self.score, self.margin):
            if isinstance(v, bool) or not isinstance(v, Real) or isnan(float(v)):
                raise ValueError("Thresholds must be real, possibly infinite")
        if self.margin < 0:
            raise ValueError("A tie is not enough for a substitution")

    def accepts(self, hit):
        return hit is not None and hit.score > self.score and hit.gap > self.margin

    @classmethod
    def calibrate(cls, examples, *, alpha=0.05):
        """Estimate upper tails using only queries known to be absent.

        The rank argument supposes the next absent observation and the sample
        are exchangeable. It gives no guarantee across changes of style.
        """
        from fractions import Fraction
        from math import ceil

        if isinstance(alpha, bool) or not isinstance(alpha, Real) or not 0 < alpha < 1:
            raise ValueError("Expected 0 < alpha < 1")
        values = tuple(examples)
        if not values or not all(isinstance(v, Hit) and v.other is not None for v in values):
            raise ValueError("Supply nonblank missing examples from at least two addresses")
        rank = ceil((1 - Fraction(str(alpha))) * (len(values) + 1))
        if rank > len(values):
            return cls(float("inf"), float("inf"))
        return cls(sorted(v.score for v in values)[rank - 1], sorted(v.gap for v in values)[rank - 1])


@dataclass(frozen=True)
class Hit:
    """Best reference column, best view in it, and next *distinct* column."""

    position: int
    view: int
    score: float
    other: int | None
    runner_up: float | None
    gap: float


@dataclass(frozen=True)
class Alignment:
    """Compare observations to examples. No input glyph is changed in place."""

    query: Tape
    references: tuple[Tape, ...]
    hits: tuple[Hit | None, ...]

    def __post_init__(self):
        if len(self.hits) != len(self.query):
            raise ValueError("Missing decisions")

    def _item(self, i):
        if not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= len(self.hits):
            raise IndexError("An original position is required")
        return self.hits[i]

    def original(self, i):
        self._item(i)
        return quote(self.query, i, i + 1)

    def candidate(self, i, *, witness=False):
        h = self._item(i)
        if h is None:
            return None
        return quote(self.references[h.view if witness else 0], h.position, h.position + 1)

    def return_at(self, i, gate):
        """Return a verifiable original or canonical quotation."""
        return self.candidate(i) if gate.accepts(self._item(i)) else self.original(i)

    def projection(self, gate):
        """Attach optional reference readings to accepted positions *after* ranking."""
        names = self.references[0].doc.readings
        return Lens(
            tuple(
                names[h.position] if gate.accepts(h) else self.query.doc.readings[i]
                for i, h in enumerate(self.hits)
            )
        )

    def visual(self, gate):
        """A separate blind working tape. Use return_at() for original coordinates."""
        from ..stream_folio import LIMIT, Folio, PIXELS
        from ..stream_scroll_input import Document

        source = self.references[0].cells
        cells = tuple(
            source[h.position] if gate.accepts(h) else g
            for g, h in zip(self.query.cells, self.hits, strict=True)
        )
        index = []
        area = start = total = 0

        def segment(end):
            index.append(
                dict(kind="stream", start=start, stop=end, visual=Folio(cells[start:end]).fingerprint)
            )

        for j, g in enumerate(cells):
            cost = g.width * g.height
            if j - start >= LIMIT or area + cost > PIXELS:
                segment(j)
                start = j
                area = 0
            total += cost
            if total > 256_000_000:
                raise ValueError("Derived image stream exceeds 256 megapixels")
            area += cost
        segment(len(cells))
        return Tape(Document(cells, tuple(index), (None,) * len(cells)))


def _masks(tape):
    if not isinstance(tape, Tape):
        raise TypeError("Use ILM.stream to create a reference or query")
    return tuple(map(mask, tape.cells))


def _encode(encoder, items, batch, compact):
    device = next(encoder.parameters()).device
    # Encode an identical measured impression once, independently of its labels.
    ranks = {}
    slots = [ranks.setdefault(m, len(ranks)) for m in items]
    keys = list(ranks)
    if not slots:
        raise ValueError("No measured impressions")
    parts = []
    with torch.autocast(device_type=device.type, enabled=False):
        for i in range(0, len(keys), batch):
            a = np.frombuffer(b"".join(keys[i : i + batch]), np.uint8).reshape(-1, SIDE, SIDE)
            data = torch.tensor(a, device=device, dtype=torch.float32) / 255.0
            parts.append(encoder(data))
    codes = _encoded(torch.cat(parts), compact)
    if len(codes) != len(keys):
        raise ValueError("Expected one vector per impression")
    return codes[slots]


def _best(query, keys, visible, slots, compact, chunk):
    # Each block contributes its first and second best addresses in that order.
    # The maximum of any block's remaining entries cannot outrank its second.
    values = []
    positions = []
    faces = []
    with torch.autocast(device_type=query.device.type, enabled=False):
        for i in range(0, keys.shape[1], chunk):
            group = keys[:, i : i + chunk]
            found = visible[:, i : i + chunk]
            # Exact sums for 128 signed-byte products. For floating inputs
            # round once to binary32 after a binary64 dot for stable ties.
            if compact:
                scores = query.float() @ group.float().transpose(1, 2)
            else:
                scores = (query.double() @ group.double().transpose(1, 2)).float()
            scores.masked_fill_(~found[:, None, :], -torch.inf)
            table, arg = scores.max(dim=0)
            for _ in range(min(2, table.shape[1])):
                score, k = table.max(dim=1)
                values.append(score)
                faces.append(arg.gather(1, k[:, None]).squeeze(1))
                positions.append(k + i)
                table.scatter_(1, k[:, None], -torch.inf)
    v, p, f = [torch.stack(items, 1) for items in (values, positions, faces)]
    top, w = v.max(dim=1)
    j = w[:, None]
    key = p.gather(1, j).squeeze(1)
    witness = f.gather(1, j).squeeze(1)
    v.scatter_(1, j, -torch.inf)
    second, alt = v.max(dim=1)
    other = p.gather(1, alt[:, None]).squeeze(1)
    for (a, b), (pos, face, o) in zip(
        torch.stack((top, second), 1).tolist(),
        torch.stack((key, witness, other), 1).tolist(),
        strict=True,
    ):
        if not np.isfinite(a) or (len(slots) > 1 and not np.isfinite(b)):
            raise ArithmeticError("Invalid match")
        yield Hit(
            slots[pos],
            face,
            _unit(a, compact),
            slots[o] if len(slots) > 1 else None,
            _unit(b, compact) if len(slots) > 1 else None,
            _unit(a - b, compact),
        )


class Alphabet:
    """Examples in the same column name one address. First row is returned.

    Blank auxiliary cells mean "no example". Scores use the strongest of
    the supplied views. Equal columns prefer the earliest canonical address.
    All readings, when present, are for projection and inspection only.
    """

    @torch.inference_mode()
    def __init__(self, encoder, reference, *variants, compact=False, batch=256):
        _batch(batch)
        if len(variants) > 15 or not isinstance(compact, bool):
            raise ValueError("Use up to sixteen impressions and boolean compact")
        if any(m.training for m in encoder.modules()):
            raise ValueError("Index a fixed encoder in evaluation mode")
        first = _masks(reference)
        self.slots = tuple(i for i, b in enumerate(first) if b is not None)
        if not self.slots:
            raise ValueError("First tape must contain ink")
        self.references = (reference,) + variants
        self.encoder = encoder
        self.compact = compact
        self._version = self._stamp()
        rows = []
        present = []
        for t in self.references:
            raw = first if t is reference else _masks(t)
            if len(raw) != len(first) or any(x is not None and y is None for x, y in zip(raw, first)):
                raise ValueError("Additional views must align with the first tape")
            ok = [raw[i] is not None for i in self.slots]
            items = [raw[i] if raw[i] is not None else first[i] for i in self.slots]
            rows.extend(items)
            present.append(ok)
        # Deduplicate across *all* views so the batch shape cannot untie copies.
        self._codes = _encode(encoder, rows, batch, compact).reshape(len(present), len(self.slots), DIM)
        self._visible = torch.tensor(present, device=self._codes.device, dtype=torch.bool)

    def _stamp(self):
        return tuple((id(x), x._version, str(x.device), x.dtype) for x in self.encoder.parameters())

    @property
    def vector_bytes(self):
        return self._codes.numel() * self._codes.element_size()

    @torch.inference_mode()
    def align(self, tape, *, batch=256, chunk=4096):
        _batch(batch)
        if not isinstance(chunk, int) or isinstance(chunk, bool) or not 1 <= chunk <= 16384:
            raise ValueError("Use 1 to 16384 addresses per block")
        if self._version != self._stamp() or any(m.training for m in self.encoder.modules()):
            raise ValueError("The encoder changed. Rebuild the index")
        seen = _masks(tape)
        slots = [j for j, m in enumerate(seen) if m is not None]
        result = [None] * len(seen)
        if slots:
            embedded = _encode(self.encoder, [seen[j] for j in slots], batch, self.compact)
            # Limit the largest group of per-view scores and the number of finalist columns.
            n = 4_194_304
            step = min(
                batch,
                max(1, n // (len(self.references) * min(chunk, len(self.slots)))),
                max(1, n // (2 * len(self.slots) // chunk + 2)),
            )
            for j in range(0, len(slots), step):
                keys = embedded[j : j + step]
                hits = _best(keys, self._codes, self._visible, self.slots, self.compact, chunk)
                for idx, h in zip(slots[j : j + step], hits, strict=True):
                    result[idx] = h
        return Alignment(tape, self.references, tuple(result))
