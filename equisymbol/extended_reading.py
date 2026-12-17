"""Reuse the same short reader on an entire stream of positioned glyphs.

This module never reads a string in order to locate an answer. Only the
post-selection Reply can turn known marks into characters.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from .field_system import _quotation
from .overlap_law import windows, reconcile, LIMIT, SPAN, METHODS
from .phrase_reader import Field
from .uncertain_page import Reply
from .visual_cache import identity
from .visual_runs import expected


@dataclass(frozen=True)
class Optics:
    keys: np.ndarray
    rows: torch.Tensor
    identities: np.ndarray
    misses: int

    @staticmethod
    def measure(model, cells, names):
        # Keep the equality relation even for unmatched, unencoded shapes.
        label = np.fromiter(
            (names.setdefault(identity(g), len(names)) for g in cells), "i4", count=len(cells)
        )
        values, unknown = model.cache.lookup(model.language.writer.writer.camera, cells)
        return Optics(
            np.fromiter(map(model._key, cells), np.uint16, count=len(cells)),
            values.to(model.device),
            label,
            unknown,
        )


def _field(execution, keys, rows, layout, q):
    """Identical unpadded requests to Execution. Keep every legal score."""
    n = len(keys)
    group = execution.lexicon.group(keys, [[q, n - q]])
    used = int(group.lengths[0])
    if rows.shape != (n, 384) or not 1 <= q < n <= LIMIT or layout.shape != (n, 18):
        raise ValueError("Misaligned window")
    device = execution.device

    def index(values):
        return torch.as_tensor(
            np.asarray(values, dtype="i4").reshape(1, -1), device=device, dtype=torch.long
        )

    return Field(
        index(group.words[0, :used]),
        index(group.owners),
        rows[None],
        torch.as_tensor(layout, device=device, dtype=torch.float32)[None],
        index([q, n - q]),
    )


@dataclass(frozen=True)
class Readings:
    page: object
    q: int
    scores: dict

    def combine(self, *, erase=False, methods=METHODS):
        return reconcile(self.scores[erase], len(self.page), self.q, methods=methods)

    def report(self, result, method):
        a, b, prob = result.top(method)
        view = self.page.native.field
        return Reply(view.stream(a, b), view.stream(a, b, proposed=True), a, b, prob, view)


class Extended:
    """An immutable view for several questions about one observed page.

    Reopen the view after a glyph edit. A full reading uses only the working
    glyphs. Every returned rectangle and the evidence stream are original.
    """

    @torch.inference_mode()
    def __init__(self, page):
        if len(page) < 1:
            raise ValueError("No visible marks")
        self.page = page
        self.reader = page.model
        self.names = {}
        self.ink = Optics.measure(self.reader, page.slice(0, len(page)).cells, self.names)

    @torch.inference_mode()
    def score(self, question, *, erase=(False,)):
        reader = self.reader
        execution = reader.attention
        prompt = reader.model.prepare(question).working.visual
        n, q = len(self.page), len(prompt)
        cuts = windows(n, q)
        head = Optics.measure(reader, prompt.cells, self.names.copy())
        scores = {e: [] for e in erase}
        for i, j in cuts:
            keys = np.concatenate((head.keys, self.ink.keys[i:j]))
            row = torch.cat((head.rows, self.ink.rows[i:j]))
            matches = (head.identities[:, None] == self.ink.identities[None, i:j]).astype("f4")
            detail = expected(head.identities, matches)
            for e in sorted(scores):
                if e:
                    # No optical key, question content or source-question agreement.
                    keys[:q] = 0
                    row[:q].zero_()
                    detail[:, 8:] = 0
                field = _field(execution, keys, row, detail, q)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=reader.device.type == "cuda"):
                    logits = execution.net(field)
                scores[e].append(logits.reshape(-1, SPAN)[q:].float().cpu().numpy())
        return Readings(self.page, q, scores)


@torch.inference_mode()
def ask(page, question, *, method):
    prompt = page.model.model.prepare(question).working.visual
    if len(prompt) + len(page) <= LIMIT:
        return page.ask(question)
    if method not in METHODS:
        raise ValueError("Choose an explicit long-page scoring rule")
    reading = Extended(page).score(prompt)
    joined = reading.combine(methods=(method,))
    data = _quotation(reading.report(joined, method))
    return dict(data, method=method, windows=[list(r) for r in joined.cuts])
