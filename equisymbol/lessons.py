"""Teach a writer from visible corrections, including copies with no spelling.

Forward print names exist only at the typed training boundary. A lesson
contains an anonymous source page and an edited history with explicit
picture boundaries. Earlier intervened marks can condition the loss
without ever becoming training targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from radial import stream_written_page as native
from radial import stream_visible_reply as net
from radial import stream_visible_steps as steps
from radial import glyph_law as law
from radial.stream_folio import Folio
from radial.stream_selection_base import ROOT, asset
from radial.ilm.pen import FILES, INVERSE

from .continuation import History
from .quotation import occurrences, Intervals, log_mass

ALIASES = "2717318cb79673ca65d70822cc99598867a3d912e60f5b92e011d9dcea113e97"
PICTURES = "36cccd2e0a7c58ea46e0a95aed85dad094b8a154a1ea6732b8026115509189bb"


@lru_cache(maxsize=1)
def _press():
    singles = asset(ROOT, FILES / "unambiguous.i32", INVERSE)
    choices = asset(ROOT, Path("models/glyph-stream/lessons/aliases.json"), ALIASES)
    bank = asset(ROOT, FILES / "paint.u8", PICTURES).read_bytes()
    labels = np.frombuffer(singles.read_bytes(), dtype="<i4")
    groups = dict(json.loads(choices.read_bytes()))
    names = {}
    for i, v in enumerate(labels):
        for code in [int(v)] if v >= 0 else groups[i]:
            names[chr(code)] = i
    if len(names) != 37951 or len(set(names.values())) != len(labels) or len(bank) != len(labels) * 256:
        raise ValueError("Inconsistent print alphabet")
    return names, bank


def print_answer(text: str) -> History:
    """Print a teaching target. Multiple names may yield the same physical target."""
    if not isinstance(text, str) or len(text) > 2047:
        raise ValueError("Expected up to 2047 printed marks")
    book, bank = _press()
    cells = []
    for n, c in enumerate(text):
        i = book.get(c)
        if i is None:
            raise ValueError(f"No drawing for U+{ord(c):04X} at {n}. Supply a visible source interval.")
        cells.append(native.square(bank[256 * i : 256 * (i + 1)]))
    return History(Folio(tuple(cells)), ("stamp",) * len(cells))


def quote_answer(source: Folio, start: int, stop: int) -> History:
    """Lift the exact half-open interval, retaining native dimensions, bytes and width."""
    if (
        not isinstance(source, Folio)
        or not all(isinstance(i, int) and not isinstance(i, bool) for i in (start, stop))
        or not 0 <= start < stop <= len(source)
    ):
        raise ValueError("Invalid source interval")
    return History(Folio(source.cells[start:stop]).strip_labels(), (stop - start,))


def concatenate(*parts: History | str) -> History:
    out = []
    boundaries = []
    for p in parts:
        if isinstance(p, str):
            p = print_answer(p)
        if not isinstance(p, History):
            raise TypeError("Supply text or an anonymous edited strip")
        out.extend(p.visual.cells)
        boundaries.extend(p.events)
    return History(Folio(tuple(out)), tuple(boundaries))


@dataclass(frozen=True)
class Lesson:
    """One visible request, edited reply and first event carrying supervision.

    Every lesson teaches an actual end. To supervise only an ending,
    pass the length of the history as 'start'. The earlier portion can
    contain arbitrary edited pixels that the drawing pen cannot emit.
    """

    page: native.Page
    answer: History
    start: int = 0

    def __post_init__(self):
        if (
            not isinstance(self.page, native.Page)
            or not isinstance(self.answer, History)
            or not isinstance(self.start, int)
            or isinstance(self.start, bool)
            or not 0 <= self.start <= len(self.answer.events) < 2048
        ):
            raise ValueError("A lesson must fit the visual page and leave one step for the stop")

    @classmethod
    def make(cls, pipe, question, answer, *, source=None, start=0):
        def ink(x):
            if isinstance(x, Folio):
                return x.strip_labels()
            return pipe.prepare(x).working.visual.strip_labels()

        q = native.Page.query(ink(question), passage=None if source is None else ink(source))
        return cls(q, concatenate(answer), start)


@dataclass(frozen=True)
class Evidence:
    """One summed loss and integer coverage counts. Divide by actions, including ends."""

    verbs: torch.Tensor
    drawings: torch.Tensor
    copies: torch.Tensor
    actions: int
    marks: int
    intervals: int
    occurrences: int
    forecasts: int
    direction: torch.Tensor

    @property
    def nll(self):
        return self.verbs + self.drawings + self.copies


def _targets(lesson, bank):
    parts = native.reenter(lesson.answer.visual, lesson.answer.boundaries)
    op = []
    drawings = []
    lifts = []
    for j, p in enumerate(parts):
        if j < lesson.start:
            op.append(net.IGNORE)
        elif not isinstance(p, native.Fragment):
            op.append(net.FIND if p == native.FIND else net.BREAK)
        elif p.stamps:
            raw = native.read_bytes(p.cells.cells[0])
            if raw not in bank:
                raise ValueError(
                    f"Drawing {j} is outside the pen. Use a matching copy or leave it in the prefix."
                )
            drawings.append(bank[raw])
            op.append(net.DRAW)
        else:
            # Occurrences are legal only inside a contiguous run of pictures.
            # Structural markers are never equal to a physical glyph.
            spans = tuple(occurrences(lesson.page.positions, p.cells.cells))
            if not spans:
                raise ValueError(f"Copied event {j} has no exact source occurrence")
            lifts.append(spans)
            op.append(net.LIFT)
    return parts, op + [net.HALT], drawings, lifts


def _padded(values):
    return torch.nn.utils.rnn.pad_sequence(values, batch_first=True)


@torch.no_grad()
def _measure(camera, pages, programs, device):
    # Some cameras use inference_mode internally. Fresh tensors cross the
    # gradient boundary, not their original inference-mode storage.
    view = native.observe(camera, pages, device)
    histories = []
    for parts, *_ in programs:
        initial = steps.fresh(1, device)
        body = native.feedback(camera, parts, device)
        histories.append(initial if body is None else steps.append(initial, body))
    hist = net.Canvas(*(_padded([x[0] for x in entries]) for entries in zip(*histories, strict=True)))
    return view.pixels.clone(), view.roles.clone(), hist


def _pack(a, programs, examples):
    # Right-padding only. An intervention boundary can be different in
    # each row. Horizon never receives a target in the unscored prefix.
    return _padded(
        [x[lesson.start : len(p[1])] for x, p, lesson in zip(a, programs, examples, strict=True)]
    )


def _copies(model, memory, hidden, coordinates, spans):
    if not spans:
        return hidden.new_zeros((), dtype=torch.float32)
    # Bound the cost of gathering the page per supervised lift.
    terms = []
    stride = max(1, min(32, 8192 // memory.key.size(2)))
    for j in range(0, len(spans), stride):
        idx = coordinates[j : j + stride]
        a, b = idx.unbind(-1)
        ranges = Intervals.pack(spans[j : j + stride], hidden.device)
        m = steps.take(memory, a)
        terms.append(-log_mass(model, m, hidden[a, b][:, None, :], ranges).sum())
    return torch.stack(terms).sum()


class VisualLoss:
    """Teacher-forced likelihood on a specified set of visible event boundaries.

    Equivalent *copy origins* are summed exactly. A draw and a copy
    remain separate events. They need not use the same camera transform.
    """

    def __init__(self, writer):
        self.writer = writer
        head = writer.model.paint
        if not isinstance(head, law.Shared):
            raise TypeError("Use the hierarchical drawing pen")
        self.index = {row.tobytes(): i for i, row in enumerate(head.bank.cpu().numpy())}
        if len(self.index) != head.total:
            raise ValueError("Duplicate picture in the physical bank")

    def __call__(self, examples, *, teacher=None, predictor=None, mode="ahead"):
        rows = tuple(examples)
        if not rows or not all(isinstance(c, Lesson) for c in rows):
            raise ValueError("Supply a nonempty collection of lessons")
        if (teacher is None) != (predictor is None):
            raise ValueError("Pair the teacher and predictor")
        model = self.writer.model
        device = model.angle.device
        programs = [_targets(c, self.index) for c in rows]
        n = max(len(p[1]) for p in programs)
        if n > model.cfg.groups:
            raise ValueError("The reply including the end exceeds capacity")
        op = torch.tensor([t + [net.IGNORE] * (n - len(t)) for _, t, _, _ in programs], device=device)
        target = [g for p in programs for g in p[2]]
        spans = [s for p in programs for s in p[3]]
        pixels, roles, hist = _measure(self.writer.camera, [r.page for r in rows], programs, device)
        memory = model.encode(pixels, roles)
        h, _ = model.decode(memory, hist)
        gate = model.verbs(memory, h)
        # Enforce the same no-source exclusion as free decoding.
        lift = gate[..., net.LIFT].masked_fill(~memory.cells.any(-1)[:, None], -torch.inf)
        scores = torch.cat((gate[..., : net.LIFT], lift[..., None], gate[..., net.LIFT + 1 :]), -1)
        verbs = F.cross_entropy(
            scores.flatten(0, 1), op.flatten(), ignore_index=net.IGNORE, reduction="sum"
        )
        drawings = h.new_zeros((), dtype=torch.float32)
        if target:
            draws = model.stroke(h[op == net.DRAW])
            drawings = model.paint.study(draws, torch.tensor(target, dtype=torch.long, device=device))
        copies = _copies(model, memory, h, (op == net.LIFT).nonzero(), spans)
        count = sum(len(p[1]) - c.start for c, p in zip(rows, programs, strict=True))
        distance = h.new_zeros((), dtype=torch.float32)
        sites = 0
        if teacher is not None:
            if teacher is model or teacher.training:
                raise ValueError("Use a separate fixed teacher")
            with torch.no_grad():
                teacher_state, _ = teacher.decode(teacher.encode(pixels, roles), hist)
            online = _pack(h, programs, rows)
            reference = _pack(teacher_state, programs, rows)
            lengths = torch.tensor(
                [len(p[1]) - c.start for c, p in zip(rows, programs, strict=True)], device=device
            )
            mask = torch.arange(online.size(1), device=device)[None, :] < lengths[:, None]
            result = predictor(online, reference, mask, mode=mode)
            distance = result.distance
            sites = int(result.count.item())
        return Evidence(
            verbs,
            drawings,
            copies,
            count,
            len(target),
            len(spans),
            sum(map(len, spans)),
            sites,
            distance,
        )
