"""Measure one drawing at a time without recognizing it or predicting a character ID."""

from __future__ import annotations
import torch
from torch.nn import functional as F

from .stream_atlas import features
from .stream_foreign_vision import Individual
from .stream_visual_match import CHANNELS, NEW, OLD, STYLE


class Camera:
    """Append a second native optical description. Use the large tower only if supplied."""

    def __init__(self, reader, stem, vision=None):
        if reader.model.training or stem.training or reader.views != 4:
            raise ValueError("Expected frozen optical encoders")
        self.reader = reader
        self.stem = stem
        self.vision = Individual(vision) if vision is not None else None

    @torch.inference_mode()
    def __call__(self, ink, chunk=256):
        if ink.dtype != torch.uint8 or tuple(ink.shape[1:]) != (48, 48) or not len(ink) or chunk <= 0:
            raise ValueError("Expected 48 pixel high-ink observations")
        result = []
        for x in ink.split(chunk):
            a = features(self.reader.model, x, self.reader.views, chunk)
            b = self.stem(x)
            if a.shape != (len(x), OLD) or b.shape != (len(x), NEW + STYLE):
                raise ValueError("Observation geometry changed")
            columns = [a.float(), b.float()]
            if self.vision is not None:
                columns.insert(0, F.normalize(self.vision(x), dim=-1))
            result.append(torch.cat(columns, -1))
        answer = torch.cat(result)
        if not torch.isfinite(answer).all() or (self.vision is None and answer.size(1) != CHANNELS):
            raise ArithmeticError("Invalid glyph coordinates")
        return answer
