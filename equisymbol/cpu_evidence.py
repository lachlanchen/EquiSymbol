"""CPU visual question contraction. One dot product per distinct query class.

Different GEMM tiles can round an identical inner product differently. The
page law has a single variable per class. Expand its incidences only after
normalization, then mask marks outside the alphabet.
"""

import torch
from .alphabet_attention import AlphabetReader, sequential
from .open_page import OpenPage, _look, open_page as _open
from .uncertain_page import Observation
from .visual_runs import expected, MAX_CELLS


def grouped(x, keys, values, scale, slots, gaps, query, keep, threshold, block=1024):
    active, inv = torch.unique(query, return_inverse=True)
    compact, winner, mean = sequential(
        x,
        keys,
        values,
        scale,
        slots,
        gaps,
        active,
        torch.ones_like(active, dtype=torch.bool),
        threshold,
        block,
    )
    rows = expand(compact[3:], inv, keep)
    return torch.cat((compact[:3], rows)), winner, mean


def expand(rows, inv, keep):
    return rows.index_select(0, inv).masked_fill_(~keep[:, None], 0)


def lookup(state, keys, scale, query, keep):
    active, inv = torch.unique(query, return_inverse=True)
    rows = _look(state, keys, scale, active, torch.ones_like(active, dtype=torch.bool))
    return expand(rows, inv, keep)


class CpuReader(AlphabetReader):
    def __init__(self, model):
        super().__init__(model, capture=False)
        if self.device.type != "cpu":
            raise ValueError("Use this contraction on the CPU")
        self.contraction = grouped

    def open(self, source):
        f = _open(self, source)
        return Page(f.field, self, f._state)


class Page(OpenPage):
    @torch.inference_mode()
    def observe(self, question):
        r = self._reader
        q = r.model.prepare(question).working.visual
        if not 1 <= len(q) < MAX_CELLS:
            raise ValueError("Use a nonempty question fitting within the reading window")
        if len(q) + len(self) > MAX_CELLS:
            return Observation(self.field, q, None, None, None, None, None, r.empty)
        labels, query, keep, head = r._question(q)
        match = lookup(self._state, r.keys, r.scale, query, keep)
        layout = expected(labels, match.numpy())
        return Observation(self.field, q, head, None, self._state.mean, None, layout, r.empty)
