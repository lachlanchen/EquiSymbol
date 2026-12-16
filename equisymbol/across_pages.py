"""Select and answer from a bundle of glyph streams.

The optional index chooses whole articles. A single band of scores for
answer intervals then runs over the chosen articles in source order.
A returned position denotes the same visible mark before and after
overlapping fields of attention. No interval spans two articles.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
import math
import numpy as np
import torch

from radial.stream_folio import Folio
from radial.stream_selection_input import INTERVAL
from radial.stream_unlabelled_reader import Page, SIDE, positions
from radial.stream_visual_quotation import blank_question

from .bundle_evidence import Bundle
from .context_reader import optical
from .evidence_pair import Selection
from .scan_intervals import Windows
from .visual_language import VisualLanguage


@dataclass(frozen=True)
class Address:
    start: int
    stop: int
    article: int
    score: float
    probability: float
    windows: int
    copies: int
    candidates: int


@dataclass(frozen=True)
class Answer:
    chosen: tuple[int, ...]
    prediction: Selection | None
    location: Address | None
    visual: Folio | None
    evidence: Folio | None
    boxes: tuple
    spelling: str | None
    issue: str | None


def limits(plan, spans):
    """Maximum legal width at each address, with zero for an article boundary."""
    n = plan.length
    lengths = np.zeros(n, np.int16)
    past = 0
    count = 0
    for lo, hi, _ in spans:
        if not past <= lo < hi <= n:
            raise ValueError("Articles must be disjoint and ordered")
        m = hi - lo
        k = min(m, INTERVAL)
        lengths[lo:hi] = INTERVAL
        lengths[hi - k : hi] = np.arange(k, 0, -1)
        count += (m - k) * k + k * (k + 1) // 2
        past = hi
    if count == 0:
        raise ValueError("No usable interval")
    return lengths, count


def merged(plan, spans, views, device):
    """Mean mass over every view, with workspace independent of the number of intervals.

    Each new window starts exactly one stride after its predecessor. All
    starts less than the stride now in the buffer can never be seen again.
    The remaining positions carry their running log mean and count into
    the next window. Invalid or page-crossing endpoints get no mass.
    """
    lengths, total = limits(plan, spans)
    allowed = torch.as_tensor(lengths, device=device)
    offsets = torch.arange(INTERVAL, device=device)
    carry = None
    peaks = []
    sums = []
    addresses = []
    for (start, stop), block in zip(plan, views, strict=True):
        n = stop - start
        if block.shape != (n, INTERVAL):
            raise ValueError("Expected an interval score at every position")
        legal = offsets[None, :] < allowed[start:stop, None]
        valid = legal & (torch.arange(n, device=device)[:, None] + offsets < n)
        raw = torch.where(valid, block, -torch.inf).double()
        count = valid.to(torch.int16)
        if carry is not None:
            value, tally = carry
            width = len(value)
            # Adding the same view again must be an exact identity. Repeated
            # log-additions followed by subtracting log(n) can break that tie.
            new = raw[:width]
            count[:width] += tally
            mean = (
                torch.logaddexp(value + tally.double().log(), new)
                - count[:width].clamp_min(1).double().log()
            )
            raw[:width] = torch.where((tally == 0) | (new == value), new, mean)
        finish = n if stop == plan.length else plan.step
        closed = raw[:finish]
        maximum, arg = closed.flatten().max(0)
        peaks.append(maximum)
        sums.append(closed.flatten().logsumexp(0))
        addresses.append(arg + start * INTERVAL)
        carry = raw[finish:], count[finish:]
    z = torch.stack(peaks)
    score, field = z.max(0)
    flat = torch.stack(addresses).gather(0, field.reshape(1))[0]
    prob = (score - torch.stack(sums).logsumexp(0)).exp()
    mass, p, selected = torch.stack((score, prob, flat.double())).tolist()
    if not math.isfinite(mass) or not 0 < p <= 1.0000000001:
        raise ArithmeticError("Nonfinite or empty support in the visual reader")
    begin, d = divmod(int(selected), INTERVAL)
    end = begin + d + 1
    for left, right, i in spans:
        if left <= begin < end <= right:
            return Address(
                begin - left,
                end - left,
                int(i),
                mass,
                p,
                plan.count,
                int(plan.coverage(begin, end)),
                total,
            )
    raise ArithmeticError("The chosen interval crossed an article boundary")


def page_rows(q, content, bands, device):
    """Gather page fields without manufacturing pixels at the overlap."""
    width = len(q) + max(b - a for a, b in bands)
    keys = np.zeros((len(bands), width), dtype=np.int32)
    layout = np.zeros((len(bands), width, SIDE), dtype=np.uint8)
    sizes = np.empty((len(bands), 2), dtype=np.int64)
    for j, (a, b) in enumerate(bands):
        m = len(q) + b - a
        keys[j, : len(q)] = q
        keys[j, len(q) : m] = content[a:b]
        layout[j, :m] = positions(keys[j, :m], len(q))
        sizes[j] = (len(q), b - a)
    return Page(
        torch.as_tensor(keys, device=device),
        torch.as_tensor(layout, device=device),
        None,
        torch.as_tensor(sizes, device=device),
    )


class AcrossPages:
    """One frozen visual reader for the single-source and multiple-source interfaces."""

    def __init__(self, reader, layer, selector=None, *, batch=16):
        if not 1 <= batch <= 32:
            raise ValueError("Use one through 32 windows per batch")
        if reader.layer.training or reader.eye.training:
            raise ValueError("Freeze both reading and visual modules")
        self.context = reader
        self.layer = layer
        self.selector = selector
        self.batch = batch

    @property
    def device(self):
        return self.context.device

    def prepare(self, question, articles):
        return Bundle.prepare(self.layer, question, articles)

    def _bank(self, source, q, content):
        # Only measured images enter this bank. Remap to dense local addresses
        # before gathering the 384 values. The numerical order is immaterial.
        unique, inv = np.unique(np.concatenate((q, content)), return_inverse=True)
        cells = [source.pictures.cells[k] for k in unique]
        if hasattr(self.context, "fixed"):
            rows, _ = self.context.fixed.lookup(self.context.eye, cells)
        else:
            rows = optical(self.context.eye, cells)
        bank = torch.cat([torch.zeros((1, 384)), rows], 0).to(self.device)
        positions = inv.astype(np.int32) + 1
        return bank, positions[: len(q)], positions[len(q) :]

    def _fields(self, plan, source, q, content, erased):
        bank, q, content = self._bank(source, q, content)
        parts = iter(plan)
        while bands := tuple(islice(parts, self.batch)):
            screen = page_rows(q, content, bands, self.device)
            if erased:
                screen = blank_question(screen)
            output = self.context.layer(screen, bank).reshape(len(bands), -1, INTERVAL)
            for i, (begin, end) in enumerate(bands):
                yield output[i, len(q) : len(q) + end - begin]

    @torch.inference_mode()
    def read(self, source, *, erased=False, project=True):
        """Take a prepared Bundle. Erasure applies to the selector and to every window."""
        if (
            not isinstance(source, Bundle)
            or not isinstance(erased, bool)
            or not isinstance(project, bool)
        ):
            raise ValueError("Supply a prepared bundle and boolean options")
        predicted = None if self.selector is None else source.route(self.selector, erased)
        chosen = predicted.indices if predicted else tuple(range(len(source.articles)))
        q = source.question
        content, spans = source.join(chosen)
        if not spans:
            return Answer(chosen, predicted, None, None, None, (), None, "no_visible_source")
        try:
            plan = Windows(len(q), len(content))
        except ValueError:
            return Answer(chosen, predicted, None, None, None, (), None, "question_outside_capacity")
        views = self._fields(plan, source, q, content, erased)
        winner = merged(plan, spans, views, self.device)
        article = source.articles[winner.article]
        ink, raw, boxes = article.extract(source.pictures, winner.start, winner.stop)
        # One spelling projection, only after the final choice. Use the same
        # digit head as the integrated model without loading a second pen.
        spelling = VisualLanguage.posterior(self, ink).map().text if project else None
        return Answer(chosen, predicted, winner, ink, raw, boxes, spelling, None)

    def ask(self, question, articles, **options):
        return self.read(self.prepare(question, articles), **options)
