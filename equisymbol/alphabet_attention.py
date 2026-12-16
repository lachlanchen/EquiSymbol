"""Pass all optical alternatives to a shared visual reader in bounded space.

Use AlphabetReader(model, capture=True).read(question, page) on CUDA. Inputs
may be typed, tokenized, photographed or supplied as a stream of pictures. A
Reply contains the selected original ink even when spelling is unavailable.
The language model, including its writer, remains available as reader.language.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, PIXELS

from .alphabet_lines import library, measure
from .uncertain_page import Reader, MAX_OUTPUT
from .visual_features import MIN_POSTERIOR, MAX_VECTORS
from .visual_runs import MAX_CELLS


def sequential(x, keys, values, scale, slots, gaps, query, keep, threshold, block=1024):
    """Portable contraction with one partial vector sum per page center.

    Positions in the question may coincide. They point to the same class
    probability and must not duplicate an entry in the denominator.
    """
    if not len(keys) or not len(x) or block < 1 or len(keys) != len(values) or len(keys) != len(slots):
        raise ValueError("Require one nonempty visual alphabet")
    high, winner, total, weighted = None, None, None, None
    for first in range(0, len(keys), block):
        score = (x @ keys[first : first + block].T).float() * scale
        peak, candidate = score.max(-1)
        candidate += first
        current = peak if high is None else torch.maximum(high, peak)
        mass = (score - current[:, None]).exp()
        numerator = mass @ values[first : first + block].float()
        norm = mass.sum(-1)
        if high is None:
            winner, weighted, total = candidate, numerator, norm
        else:
            correction = (high - current).exp()
            weighted = weighted * correction[:, None] + numerator
            total = total * correction + norm
            winner = torch.where(peak > high, candidate, winner)
        high = current
    mean = torch.where(gaps[:, None], values[0].float(), weighted / total[:, None])
    which = torch.where(gaps, 0, winner)
    confidence = torch.where(gaps, 1, total.reciprocal())
    member = slots.index_select(0, which)
    display = torch.where(gaps | ((confidence >= threshold) & (member > 0)), member, -1)
    logits = (x @ keys.index_select(0, query).T).float() * scale
    same = torch.exp((logits - high[:, None]).clamp_max_(0)) / total[:, None]
    same = torch.where(gaps[:, None], (query == 0).float(), same)
    same.masked_fill_(~keep[None, :], 0)
    head = torch.stack((which.float(), display.float(), confidence))
    return torch.cat([head, same.T], dim=0), which, mean


@dataclass(frozen=True)
class Pictured:
    """A single-field query with all labels removed."""

    visual: Folio

    @property
    def working(self):
        return self

    def __len__(self):
        return len(self.visual)

    @property
    def fingerprint(self):
        return self.visual.fingerprint


class QuestionInput:
    """Shape one request using the language model's training press, without an edit ledger."""

    def __init__(self, language):
        self.language = language
        self.trained = getattr(language.layer, "press", None) == "trained"
        # The key here is a single scalar. No question or sequence is stored.
        self.glyph = lru_cache(maxsize=4096)(lambda c: lexicon().alphabet.spelling.cell(c).anonymous())

    def prepare(self, value):
        if isinstance(value, Pictured):
            return value
        if self.trained and isinstance(value, str):
            if not 1 <= len(value) < MAX_CELLS:
                raise ValueError("Use a nonempty question fitting within the reading window")
            value.encode("utf-8")
            return Pictured(Folio(tuple(self.glyph(c) for c in value)))
        # Preserve all cuts, token-piece boundaries and user edits on other inputs.
        return self.language.prepare(value)


class AlphabetReader(Reader):
    """One serial, inference-only instance. The camera and language weights stay frozen."""

    @torch.inference_mode()
    def __init__(self, model, *, capture=False):
        super().__init__(model, capture=capture)
        self.language = model
        self.model = QuestionInput(model)
        self.geometry = library()[1]
        self.keys = self.keys.contiguous()
        self.values = self.values.contiguous()
        self.contraction = sequential
        if self.device.type == "cuda":
            from .alphabet_tiles import contract

            self.contraction = contract

    def _centers(self, im):
        if im.mode != "L":
            return super()._centers(im)
        page = measure(im)
        fields = []
        regions = []
        for start, grid in page.batches():
            location, states = self.bands(grid)
            boxes = page.cuts(start, location.cpu().numpy())
            if len(boxes):
                position = torch.as_tensor(boxes[:, :2].copy(), device=self.device, dtype=torch.long)
                fields.append(states[position[:, 0], position[:, 1]])
                regions.append(boxes[:, 2:])
        if not fields:
            raise ValueError("No detected centers")
        r = np.concatenate(regions)
        area = r[:, 3:5].astype("i8") - r[:, 1:3]
        if len(r) > MAX_OUTPUT or area.prod(1).sum() > 2 * PIXELS:
            raise ValueError("Excessive crop count or area")
        return r[:, 1:].copy(), r[:, 0].astype(bool), torch.cat(fields).float()

    def _moments(self, states, gaps, query, keep, recover):
        # For an overlong page only the field is returned. Avoid allocating the
        # question-by-page agreement matrix for a rejected request.
        if not recover:
            query, keep = query[:1], keep[:1]
        outputs = []
        with torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext():
            for start in range(0, len(states), MAX_VECTORS):
                stop = start + MAX_VECTORS
                x = self.eye.key(states[start:stop]).to(self.keys.dtype)
                outputs.append(
                    self.contraction(
                        x,
                        self.keys,
                        self.values,
                        self.scale,
                        self.space.slots,
                        gaps[start:stop],
                        query,
                        keep,
                        MIN_POSTERIOR,
                    )
                )
        if len(outputs) == 1:
            out, winner, mean = outputs[0]
        else:
            cols, ids, means = zip(*outputs, strict=True)
            out, winner, mean = torch.cat(cols, 1), torch.cat(ids), torch.cat(means)
        sent = out.cpu().numpy()
        if not np.isfinite(sent).all():
            raise ArithmeticError("Invalid optical summary")
        return sent, winner, mean if recover else None
