"""Normalized additive projection for an isolated glyph on CPU.

The address tensor is small enough for signed 16-bit indices. Weight and
normalization are independent of the number of images in the query.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
from .stream_script_ink import Ink


class Projection:
    def __init__(self, net: Ink):
        if (
            net.training
            or net.arm != "field"
            or net.table.device.type != "cpu"
            or net.table.dtype != torch.float32
        ):
            raise ValueError("Use a frozen CPU field reader in float32")
        self.rows = net.table.detach().clone()
        self.index = net.word.T.to(dtype=torch.int16).contiguous()
        if not torch.equal(self.index.T.long(), net.word):
            raise ValueError("Field exceeds index precision")
        if not torch.isfinite(self.rows).all():
            raise ValueError("Nonfinite weights")
        # Build lengths in small blocks, without even a transient full matrix.
        self.reciprocal = torch.empty(net.classes, dtype=torch.float32)
        for start in range(0, net.classes, 512):
            word = net.word[start : start + 512]
            raw = self.rows.index_select(0, word.flatten()).view(-1, 4, self.rows.shape[1]).sum(1)
            self.reciprocal[start : start + len(word)] = raw.norm(dim=1).clamp_min_(1e-12).reciprocal_()
        if not torch.isfinite(self.reciprocal).all():
            raise ValueError("Lengths outside operating range")

    def storage(self):
        return {k: v.numel() * v.element_size() for k, v in vars(self).items()}

    def project(self, vectors):
        """All legal scores, in address order. Evaluate only the additive part once."""
        if (
            vectors.ndim != 2
            or vectors.shape[1] != self.rows.shape[1]
            or vectors.device.type != "cpu"
            or vectors.dtype != torch.float32
        ):
            raise ValueError("Expected rows of native visual directions on CPU")
        values = F.linear(vectors, self.rows)
        idx = self.index.int()
        z = values.index_select(1, idx[0])
        for i in range(1, 4):
            z.add_(values.index_select(1, idx[i]))
        return z.mul_(self.reciprocal).mul_(32.0)

    def recover(self, vectors):
        """The ordinary ordered dot products in blocks, for numerically delicate inputs."""
        parts = []
        for block in self.index.T.split(512, 0):
            base = (
                self.rows.index_select(0, block.long().reshape(-1))
                .view(-1, 4, self.rows.shape[-1])
                .sum(1)
            )
            parts.append(F.linear(vectors, F.normalize(base)))
        return 32.0 * torch.cat(parts, 1)

    def guarded(self, vectors):
        """Revisit close modes and half-mass decisions. This is a tolerance, not a hardware guarantee."""
        scores = self.project(vectors)
        top = scores.topk(2, dim=1).values
        probability = (top[:, 0] - scores.logsumexp(dim=1)).exp()
        near = (top[:, 0] - top[:, 1] <= 0.01) | ((probability - 0.5).abs() <= 0.0025)
        if near.any():
            scores[near] = self.recover(vectors[near])
        return scores, near


def decisions(scores):
    """First address on equal scores. Return both masses used by the downstream reader."""
    probs = scores.softmax(-1)
    value, first = probs.max(1)
    probs.scatter_(1, first[:, None], -1)
    return first, value, probs.max(1).values
