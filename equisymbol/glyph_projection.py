"""A compact distribution on the regular simplex of Unicode scalar values.

For scalar i the unit vertex is sqrt(N/(N-1)) (e_i - 1/N).
A posterior has mean proportional to p - 1/N. Its inner product with a
second posterior mean only needs the dot product p @ q. For independent
digits this is a product of three short dot products. No square codebook,
million-coordinate logits or token table are built. The input image
always remains available, including when the reading is uncertain.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import torch

from radial.ilm.language import Lens
from radial.stream_folio import Folio
from radial.stream_scalar import RADIX, SIZE, Reading, join, modes, split


@dataclass(frozen=True)
class Posterior:
    """One scalar law per visible output picture. Reading is optional."""

    original: Folio
    logits: torch.Tensor

    def __post_init__(self):
        if not isinstance(self.original, Folio) or self.original != self.original.strip_labels():
            raise ValueError("Use anonymous pictures")
        if (
            not isinstance(self.logits, torch.Tensor)
            or not self.logits.is_floating_point()
            or self.logits.shape != (len(self.original), sum(RADIX))
            or not torch.isfinite(self.logits).all()
        ):
            raise ValueError("One finite three-digit logit vector per picture required")

    def map(self):
        digits, logp = modes(self.logits)
        return Reading(self.original, tuple(tuple(row) for row in digits.tolist()), tuple(logp.tolist()))

    def project(self, minimum=0.8):
        """Tentative spellings. Carry a hole if the modal probability is too low."""
        if not 0 <= minimum <= 1 or not isfinite(minimum):
            raise ValueError("Choose a threshold in [0, 1]")
        from math import log

        r = self.map()
        threshold = log(minimum) if minimum else -float("inf")
        return Lens(
            tuple(
                chr(join(d)) if v >= threshold else None for d, v in zip(r.digits, r.logp, strict=True)
            )
        )

    def log_prob(self, string):
        """Natural log probability for a specific string with one scalar per glyph."""
        if not isinstance(string, str) or len(string) != len(self.original):
            raise ValueError("Exactly one Unicode scalar for each input picture")
        labels = torch.tensor(
            [split(ord(c)) for c in string], device=self.logits.device, dtype=torch.long
        )
        labels = labels.reshape(len(string), len(RADIX))
        parts = self.logits.double().split(RADIX, -1)
        return sum(
            layer.log_softmax(-1).gather(1, labels[:, i : i + 1]).flatten()
            for i, layer in enumerate(parts)
        )

    def inner(self, other):
        """Inner products of expected unit vertices. A uniform law gives zero."""
        if not isinstance(other, Posterior) or len(self.original) != len(other.original):
            raise ValueError("Compare aligned, equally long predictions")
        a = self.logits.double().split(RADIX, -1)
        b = other.logits.to(device=self.logits.device, dtype=torch.float64).split(RADIX, -1)
        overlap = torch.stack(
            [(u.softmax(-1) * v.softmax(-1)).sum(-1) for u, v in zip(a, b, strict=True)]
        ).prod(0)
        return (SIZE * overlap - 1) / (SIZE - 1)

    def distance2(self, other):
        """Squared distance of corresponding posterior means, per cell."""
        left = self.inner(self)
        right = other.inner(other).to(left)
        return (left + right - 2 * self.inner(other)).clamp_min(0)
