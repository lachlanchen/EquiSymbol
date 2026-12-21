"""A four-way visual decision with independent control of the label and row.

The options can be anonymous strips, including symbols outside the writing bank.
The caller supplies the four alternatives. No recognition of their words, target
indices, or task router is used for a visual command.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from PIL import Image
from . import ink, prompt, reading, reading_field as f, surface
from radial.stream_folio import Glyph, Folio

ORDER = tuple(range(4))
CYCLE = (0, 2, 3, 1)
ALPHABET = "ABCD"
REQUEST = "Answer with the option's letter from the given choices directly."
ROLE = (
    "The first image is the diagram. Read the question and choices in the second image. "
    + REQUEST
)
BUDGET = (768, 512)


@dataclass(frozen=True)
class Layout:
    """Original option → row and original option → next-mark label."""

    slot: tuple[int, ...]
    tag: tuple[int, ...]

    def __post_init__(self):
        if not (sorted(self.slot) == sorted(self.tag) == list(ORDER)):
            raise ValueError("Use all four positions and all four marks")

    def indices(self):
        return tuple(self.slot.index(i) for i in ORDER)

    def align(self, by_tag):
        if len(by_tag) != 4:
            raise ValueError("Four marks required")
        return tuple(float(by_tag[j]) for j in self.tag)


def rotation(i, *, crossed=True):
    if i not in ORDER:
        raise ValueError("Choose a rotation from 0 to 3")
    shift = CYCLE[i] if crossed else i
    return Layout(tuple(j ^ i for j in ORDER), tuple(j ^ shift for j in ORDER))


CROSSED = tuple(map(rotation, ORDER))
TOGETHER = tuple(rotation(i, crossed=False) for i in ORDER)


def shifted(utilities, layouts=CROSSED):
    """Remove each sheet's arbitrary log normalizer and read in option order."""
    if len(utilities) != len(layouts) or not layouts:
        raise ValueError("Inconsistent sheets")
    z = np.asarray(
        [sheet.align(s) for sheet, s in zip(layouts, utilities, strict=True)],
        dtype=np.float64,
    )
    if not np.isfinite(z).all():
        raise ArithmeticError("Nonfinite command")
    return z - z.mean(axis=1, keepdims=True)


def decompose(utilities):
    """Orthogonal decomposition in the crossed design. Each effect sums to zero."""
    z = shifted(utilities)
    slots = np.array([o.slot for o in CROSSED])
    tags = np.array([o.tag for o in CROSSED])
    evidence = z.mean(0)
    position = np.array([z[slots == j].mean() for j in ORDER])
    marker = np.array([z[tags == j].mean() for j in ORDER])
    remaining = z - evidence - position[slots] - marker[tags]
    means = dict(
        evidence=evidence, position=position, marker=marker, residual=remaining
    )
    power = {k: float((x * x).mean()) for k, x in means.items()}
    if not np.isclose(
        sum(power.values()), float(np.mean(z * z)), rtol=1e-11, atol=1e-12
    ):
        raise ArithmeticError("Inconsistent measurement energy")
    return {key: v.tolist() for key, v in means.items()} | dict(energy=power)


@lru_cache(maxsize=5)
def caption(letter=None):
    return ink.snapshot(REQUEST if letter is None else ALPHABET[letter] + ".")


def raster(obj):
    if isinstance(obj, reading.Input):
        return obj.picture()
    if isinstance(obj, Image.Image):
        return obj.convert("RGB")
    if isinstance(obj, (str, Folio)):
        return ink.snapshot(obj)
    raise TypeError("Supply a decoded plate or visual input")


def held(obj):
    """Retain the original marks independently of their placement or resizing."""
    if isinstance(obj, Image.Image):
        obj = Folio((Glyph.from_image(obj),))
    if isinstance(obj, str):
        obj = ink.typeset(obj)
    if isinstance(obj, reading.Input):
        return reading.channel(obj.glyphs, page=obj.page)
    return reading.channel(obj)


@dataclass(frozen=True)
class Sheet:
    image: Image.Image
    boxes: tuple[tuple[int, int, int, int], ...]

    def return_crop(self, i):
        if i not in ORDER:
            raise ValueError("Invalid option")
        return self.image.crop(self.boxes[i])


class Choices:
    """One question and exactly four options, kept apart during placement."""

    def __init__(self, question, options):
        if len(options) != 4:
            raise ValueError("Expected four visible alternatives")
        self.question = raster(question)
        self.options = tuple(options)
        self.plates = tuple(map(raster, self.options))
        if any(
            im.width * im.height > ink.MAX_PIXELS
            for im in (self.question, *self.plates)
        ):
            raise ValueError("Oversized option or question")

    def sheet(self, layout):
        label = caption()
        labels = [caption(i) for i in layout.tag]
        dx = max(im.width for im in labels)
        dy = [
            max(lbl.height, p.height)
            for lbl, p in zip(labels, self.plates, strict=True)
        ]
        W = max(
            self.question.width, label.width, dx + max(i.width for i in self.plates)
        )
        H = self.question.height + sum(dy) + label.height
        if W * H > ink.MAX_PIXELS:
            raise ValueError("Split the sheet into shorter lines")
        canvas = Image.new("RGB", (W, H), ink.WHITE)
        canvas.paste(self.question, (0, 0))
        boxes = [None] * 4
        top = self.question.height
        for idx in layout.indices():
            paper = self.plates[idx]
            canvas.paste(labels[idx], (0, top))
            canvas.paste(paper, (dx, top))
            boxes[idx] = (dx, top, dx + paper.width, top + paper.height)
            top += dy[idx]
        canvas.paste(label, (0, top))
        return Sheet(canvas, tuple(boxes))

    def answer(self, index):
        if index not in ORDER:
            raise ValueError("Invalid command")
        result = held(self.options[index])
        return result


def lexical(question, options):
    if (
        not isinstance(question, str)
        or len(options) != 4
        or any(not isinstance(q, str) for q in options)
    ):
        raise ValueError("Use the supplied text for the typed comparison")
    return "\n".join(
        [question, *[ALPHABET[i] + ". " + v for i, v in enumerate(options)], REQUEST]
    )


def plane(proc, photo):
    return f.plane(proc, photo, BUDGET[0])


def build(proc, diagram, task):
    if isinstance(task, str):
        views = (diagram,)
        line = task
    elif isinstance(task, Sheet):
        views = (diagram, f.plane(proc, task.image, BUDGET[1]))
        line = ROLE
    else:
        raise TypeError("Expected the printed sheet or the typed control")
    ids = prompt.script(
        proc.tokenizer, [None] * len(views) + [line], [v.length for v in views]
    )
    return prompt.Prompt(ids, views)


class Code:
    """Four legal one-mark actions. The spatial address is recovered from the chosen mark."""

    def __init__(self, tokenizer):
        ids = [tokenizer.encode(a, add_special_tokens=False) for a in ALPHABET]
        if any(len(v) != 1 for v in ids) or not ids[0] < ids[1] < ids[2] < ids[3]:
            raise ValueError("Unsupported command alphabet")
        self.indices = tuple(m[0] for m in ids)
        root = surface.partner()
        if self.indices[-1] >= root.joint.static:
            raise ValueError("Reserved command")
        self.root = root
        self.basis = tuple(self._mark([float(i == j) for j in ORDER]) for i in ORDER)
        if tuple(i for i, _ in self.basis) != ORDER:
            raise ValueError("The visible alphabet did not round trip")
        for idx, mark in self.basis:
            if reading.channel(mark).spelling() != ALPHABET[idx]:
                raise ValueError("Address spelling mismatch")

    def _mark(self, scores):
        machine = surface.Surface(self.root)
        logits = np.full(self.root.stops[-1] + 1, -np.inf, dtype=np.float64)
        logits[list(self.indices)] = scores
        addressed = machine.step(logits)
        return self.indices.index(addressed), machine.book.render(machine.path)

    def choose(self, scores):
        xs = np.asarray(scores, dtype=np.float64)
        if xs.shape != (4,) or not np.isfinite(xs).all():
            raise ValueError("Expected four finite measurements")
        idx, marks = self._mark(xs)
        if idx != int(np.argmax(xs)) or marks != self.basis[idx][1]:
            raise ArithmeticError("Command changed")
        return idx, marks

    def from_views(self, utilities, layouts=CROSSED):
        return self.choose(shifted(utilities, layouts).mean(0))
