"""Use the answer predictor in the same camera, glyph and writer pipeline."""

from __future__ import annotations

from dataclasses import replace
from functools import cached_property
import torch

from radial.continuous_page import Selection
from radial.stream_edges import Edges
from radial.stream_folio import Folio
from radial.stream_scroll import Address
from radial.stream_visual_quotation import blank_question

from .answer_prediction import Reader
from .pipeline import Pipeline
from .vision import VisualInput


class IntervalReader:
    """Bind a single joint-address reader to the longer protected transport."""

    def __init__(self, reader):
        self.reader = reader

    @torch.inference_mode()
    def select(self, question, source, mode="aligned"):
        if mode not in ("aligned", "erased"):
            raise ValueError("Use aligned or erased")
        if not 0 < len(question) or not 0 < len(source) or len(question) + len(source) > 960:
            raise ValueError("Question and source must fit one 960-cell field")
        strip = Folio(tuple(source)).strip_labels()
        pairs = [(question.strip_labels(), strip)]
        view = self.reader.observe(pairs)
        if mode == "erased":
            view = replace(view, page=blank_question(view.page))
        selected = self.reader.choose(pairs, view)[0]
        short, changes = Edges.receive(selected.edges)
        if any(changes) or short.left != selected.left or short.subset(strip) != selected.visual:
            raise ArithmeticError("Inconsistent selected image")
        address = Address(short.left, len(selected.visual))
        if address.cells(strip.cells) != selected.visual:
            raise ArithmeticError("Inconsistent protected interval")
        return Selection(selected.visual, address.pack(), short.left, float(selected.probability))


class AnswerPipeline(Pipeline):
    """Choose where to read with visual agreement. Preserve the original camera marks.

    prepare() accepts the same mixtures as Pipeline. An explicit reader is
    required. The default line camera is local and performs no atlas search.
    read(...).visual contains the model's answer and .evidence the untouched
    cited glyphs. Changing the reader does not replace the free writer.
    """

    def __init__(self, reader, *, device="cpu", layer=None, **kwargs):
        if layer is None:
            layer = VisualInput(match=False, device=device)
        super().__init__(layer=layer, device=device, **kwargs)
        self.intervals = IntervalReader(reader)

    @cached_property
    def model(self):
        model = super().model
        if "reader" in model.__dict__:
            raise ValueError("A reader was already restored")
        model._reader = self.intervals
        return model

    @classmethod
    def load(cls, path, *, checksum, arm, device="cpu", **kwargs):
        return cls(Reader.load(path, checksum=checksum, arm=arm, device=device), device=device, **kwargs)
