"""CPU conversation reader with a page-local optical sufficient statistic.

Only turn_reader.Page consumes this view. It reads the class winner and
agreement rows, and expressly ignores the probability-weighted embedding.
Use a new sequence for each immutable photograph, exactly as with Reader.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from . import turn_reader as reader
from .alphabet_attention import sequential
from .reading_session import _classes, _PageReader
from .visual_features import MAX_VECTORS, MIN_POSTERIOR


class Block(NamedTuple):
    x: torch.Tensor
    high: torch.Tensor
    total: torch.Tensor
    winner: torch.Tensor
    display: torch.Tensor

    def match(self, keys, scale, gaps, q, keep):
        # Same dot-product shape as in the portable reference. Recomputing
        # these logits from a block of scores can change the last bits.
        logits = (self.x @ keys.index_select(0, q).T).float() * scale
        same = (
            torch.exp((logits - self.high[:, None]).clamp_max_(0)) / self.total[:, None]
        )
        same = torch.where(gaps[:, None], (q == 0).float(), same)
        same.masked_fill_(~keep[None, :], 0)
        return torch.cat((self.display, same.T), dim=0)

    @property
    def nbytes(self):
        return sum(t.untyped_storage().nbytes() for t in self)


def summarize(x, keys, scale, slots, gaps, threshold=MIN_POSTERIOR, block=1024):
    """First pass over every mark identity in the original reduction order."""
    if not len(keys) or not len(x) or block < 1 or len(keys) != len(slots):
        raise ValueError("Require one nonempty visual alphabet")
    high, winner, total = None, None, None
    for first in range(0, len(keys), block):
        score = (x @ keys[first : first + block].T).float() * scale
        peak, candidate = score.max(-1)
        candidate += first
        current = peak if high is None else torch.maximum(high, peak)
        mass = (score - current[:, None]).exp()
        norm = mass.sum(-1)
        if high is None:
            winner, total = candidate, norm
        else:
            correction = (high - current).exp()
            total = total * correction + norm
            winner = torch.where(peak > high, candidate, winner)
        high = current
    which = torch.where(gaps, 0, winner)
    confidence = torch.where(gaps, 1, total.reciprocal())
    member = slots.index_select(0, which)
    display = torch.where(gaps | ((confidence >= threshold) & (member > 0)), member, -1)
    head = torch.stack((which.float(), display.float(), confidence))
    return Block(x, high, total, which, head)


@dataclass
class _Field:
    """Owned by just one open physical page. Never attached to shared weights."""

    states: torch.Tensor
    gaps: torch.Tensor
    cells: tuple[Block, ...] = ()

    @property
    def nbytes(self):
        return sum(b.nbytes for b in self.cells)


class _View:
    def __init__(self, system, field=None):
        self._camera = system
        self._field = field

    def __getattr__(self, name):
        return getattr(self._camera, name)

    @torch.inference_mode()
    def _moments(self, states, gaps, query, keep, recover):
        if not recover:
            raise ValueError("Only use this view with the conversation page reader")
        if (
            torch.is_autocast_enabled("cpu")
            or torch.get_float32_matmul_precision() != "highest"
        ):
            raise ValueError("Use standard CPU float32 precision")
        field = self._field
        if field is None:
            # Every photographed question and every uncached call starts afresh.
            field = _Field(states, gaps)
        elif field.states is not states or field.gaps is not gaps:
            raise ValueError("Different photograph. Open a new sequence.")
        base = self._camera
        if not field.cells:
            blocks = []
            for start in range(0, len(states), MAX_VECTORS):
                span = slice(start, start + MAX_VECTORS)
                x = base.eye.key(states[span]).to(base.keys.dtype)
                blocks.append(
                    summarize(x, base.keys, base.scale, base.space.slots, gaps[span])
                )
            field.cells = tuple(blocks)
        q, k, index = _classes(query, keep)
        columns = []
        for i, b in enumerate(field.cells):
            part = gaps[i * MAX_VECTORS : (i + 1) * MAX_VECTORS]
            columns.append(b.match(base.keys, base.scale, part, q, k))
        out = torch.cat(columns, 1).numpy()
        if not np.isfinite(out).all():
            raise ArithmeticError("Invalid optical summary")
        reported = np.concatenate((out[:3], out[3:][index.numpy()]))
        return reported, torch.cat([b.winner for b in field.cells]), None


class Reader(reader.Reader):
    """Share the immutable CPU weights and lock, never a user's page state."""

    def __init__(self, source, *, retain=True):
        if type(source) is not reader.Reader or source.mode not in ("words", "motion"):
            raise ValueError("Wrap the direct English or Cited reader")
        system = source.system
        if (
            system.device.type != "cpu"
            or system.keys.dtype != torch.float32
            or system.contraction is not sequential
            or getattr(system._moments, "__func__", None) is not _PageReader._moments
        ):
            raise ValueError("Expected the direct CPU optical calculation")
        self.system = _View(system)
        self.mode, self.gap, self.words, self.lock = (
            source.mode,
            source.gap,
            source.words,
            source.lock,
        )
        self.retain = retain

    @torch.inference_mode()
    def open(self, source, *, control="live"):
        sequence = super().open(source, control=control)
        page = sequence.page
        if self.retain and page.photo:
            _, _, _, gaps, states = page.data
            page.system = _View(self.system._camera, _Field(states, gaps))
        return sequence


def retained_bytes(sequence):
    """Additional retained tensor storage. Excludes the original page and activations."""
    field = getattr(sequence.page.system, "_field", None)
    return 0 if field is None else field.nbytes
