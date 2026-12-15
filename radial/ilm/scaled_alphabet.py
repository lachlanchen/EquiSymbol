"""Compact optical tables with a separate scale for each visual impression."""

from __future__ import annotations
import torch
from .alphabet import Alphabet, Alignment, Hit, DIM, SCALE, SQUARED, _batch, _encode, _masks


def encode_vectors(values, precision):
    if (
        values.dtype != torch.float32
        or values.ndim not in (2, 3)
        or values.shape[-1] != DIM
        or not bool(values.isfinite().all())
    ):
        raise ValueError("expected finite float32 impression vectors")
    if precision == "float16":
        codes = values.half()
        if not bool(codes.isfinite().all()):
            raise ValueError("vector outside the finite half range")
        return codes, None
    if precision != "scaled":
        raise ValueError("use scaled or float16")
    scale = values.abs().amax(-1)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = ((values / scale.unsqueeze(-1)) * SCALE).round().to(torch.int8)
    return codes, scale


def products(q, k, reference_scale):
    """Rank before multiplying by any factor common to one query's row."""
    if reference_scale is None:
        return (q.double() @ k.double().transpose(1, 2)).float()
    # Absolute partial sums are bounded by 128*127**2 < 2**24.
    # Exact integer products and sums are representable in float32.
    sums = q.float() @ k.float().transpose(1, 2)
    return sums.double() * reference_scale.double().unsqueeze(1)


def search(query, keys, visible, slots, chunk):
    """Take two distinct reference columns, resolving all ties in source order."""
    q, qs = query
    k, ks = keys
    positions = []
    witnesses = []
    scores = []
    with torch.autocast(device_type=q.device.type, enabled=False):
        for i in range(0, len(slots), chunk):
            span = slice(i, i + chunk)
            table = products(q, k[:, span], None if ks is None else ks[:, span])
            table.masked_fill_(~visible[:, None, span], -torch.inf)
            best, who = table.max(0)
            for _ in range(min(2, best.shape[1])):
                values, local = best.max(1)
                positions.append(local + i)
                witnesses.append(who.gather(1, local[:, None])[:, 0])
                scores.append(values)
                best.scatter_(1, local[:, None], -torch.inf)
    finalists = torch.stack(scores, 1)
    x, j = finalists.max(1)
    finalists.scatter_(1, j[:, None], -torch.inf)
    y, r = finalists.max(1)
    winning = torch.stack(positions, 1).gather(1, torch.stack((j, r), 1))
    views = torch.stack(witnesses, 1).gather(1, j[:, None])
    one = len(slots) == 1
    scale = [1.0] * len(q) if qs is None else qs.tolist()
    for (raw, second), (p, o), (v,), factor in zip(
        torch.stack((x, y), 1).tolist(), winning.tolist(), views.tolist(), scale, strict=True
    ):
        a = raw if qs is None else raw * factor / SQUARED
        b = second if qs is None else second * factor / SQUARED
        yield Hit(slots[p], v, a, None if one else slots[o], None if one else b, a - b)


class ScaledAlphabet(Alphabet):
    """An opt-in compressed index, preserving the tape and its source addresses.

    Each valid or padded view costs 128 bytes + a four-byte scale in scaled
    mode, or 256 bytes in float16 mode. Availability adds one byte per view.
    Construction first computes the ordinary table. Storage figures are the
    resident vectors and flags, excluding the encoder, originals and scratch.
    Score thresholds need calibration for this representation and gallery.
    """

    @torch.inference_mode()
    def __init__(self, encoder, reference, *variants, precision="scaled", batch=256):
        if precision not in ("scaled", "float16"):
            raise ValueError("use scaled or float16")
        super().__init__(encoder, reference, *variants, batch=batch)
        self._precision = precision
        self._codes, self._scales = encode_vectors(self._codes, precision)

    @property
    def precision(self):
        return self._precision

    @property
    def vector_bytes(self):
        cost = self._scales
        return super().vector_bytes + (0 if cost is None else cost.numel() * cost.element_size())

    @property
    def index_bytes(self):
        return self.vector_bytes + self._visible.numel() * self._visible.element_size()

    @torch.inference_mode()
    def align(self, tape, *, batch=256, chunk=4096):
        _batch(batch)
        if not isinstance(chunk, int) or isinstance(chunk, bool) or not 1 <= chunk <= 16384:
            raise ValueError("use 1 to 16384 addresses per block")
        if self._version != self._stamp() or any(m.training for m in self.encoder.modules()):
            raise ValueError("the encoder changed, rebuild the index")
        seen = _masks(tape)
        positions = [i for i, x in enumerate(seen) if x is not None]
        matches = [None] * len(seen)
        if positions:
            codes, scales = encode_vectors(
                _encode(self.encoder, [seen[i] for i in positions], batch, False), self.precision
            )
            limit = 4194304
            step = min(
                batch,
                max(1, limit // (len(self.references) * min(chunk, len(self.slots)))),
                max(1, limit // (2 * len(self.slots) // chunk + 2)),
            )
            for j in range(0, len(positions), step):
                span = slice(j, j + step)
                query = (codes[span], None if scales is None else scales[span])
                hits = search(query, (self._codes, self._scales), self._visible, self.slots, chunk)
                for i, h in zip(positions[span], hits, strict=True):
                    matches[i] = h
        return Alignment(tape, self.references, tuple(matches))
