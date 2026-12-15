"""One lazy visual workbench. The caller chooses the task and may replace any head."""

from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property

from .language import Model, Tape
from .paper import BookInput


@dataclass(frozen=True)
class Page:
    """A reusable page. The optical layer runs once, even with multiple questions."""

    model: ILM
    tape: Tape

    def read(self, question, **options):
        return self.model.read(question, self.tape, **options)

    def write(self, question, **options):
        return self.model.write(question, self.tape, **options)

    def inspect(self, question, sites, **options):
        return self.model.inspect(question, self.tape, sites, **options)

    def replace(self, index, glyph):
        return Page(self.model, self.tape.replace(index, glyph))


class ILM(Model):
    """Read a span, predict missing visual states or generate glyphs.

    By default the reader loads the CPU span model and the writer restores
    its own ink model. Only explicit prediction and writing require Torch.
    A trained course can replace the span reader with ILM.load(file, sha256).
    Supply a layer with stream(*parts) or a custom reader or pen to extend it.
    """

    def __init__(self, *, layer=None, press="trained", device="cpu", predictor=None, **options):
        super().__init__(layer=BookInput(press=press) if layer is None else layer, **options)
        self.device = device
        self._predictor = predictor

    @classmethod
    def load(cls, file, pin, *, objective="effect", **options):
        """Use the same checkpoint for reading and masked prediction, if it has a head."""
        from .forecast import PredictiveReader

        model = super().load(file, pin, **options)
        if model._predictor is None:
            model._predictor = PredictiveReader(
                file, pin, layer=model.input, device=model.device, mode=objective
            )
        return model

    @cached_property
    def pen(self):
        if self._pen is not None:
            return self._pen
        from .pen import Printer

        return Printer(device=self.device)

    @cached_property
    def predictor(self):
        if self._predictor is not None:
            return self._predictor
        from .forecast import PredictiveReader

        if self._reader is not None:
            raise ValueError("Supply a predictor for a custom reader")
        return PredictiveReader.bundled("effect", layer=self.input, device=self.device)

    def page(self, *parts):
        return Page(self, self.stream(*parts))

    def inspect(self, question, source, sites, *, reveal=False):
        """Mask sites together. The optional diagnostic can see their true shapes afterwards."""
        return self.predictor.inspect(
            self.stream(question).blind(), self.stream(source).blind(), sites, reveal=reveal
        )
