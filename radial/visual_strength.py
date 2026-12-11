"""Learn which visual residual strength to use from the pixels of a request."""
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from torch import nn
from torch.nn import functional as F

from radial.long_vision import ResidualProjection
from radial.vision_bridge import VisionBridgeChat

GATE = Path(__file__).resolve().parents[1]/"models/vision-chat/controls/learned-visual-strength.json"
_strength = ContextVar("visual_strength", default=1.0)


def layout(image):
    gray = ImageOps.grayscale(image)
    bounds = gray.point(lambda p: 255 if p < 196 else 0).getbbox()
    crop = gray.crop(bounds) if bounds else gray
    pixel = 1.0 - np.asarray(crop.resize((72,48), Image.Resampling.BOX), dtype=np.float64)/255
    # Projection profiles and local ink density retain row and column structure.
    grid = pixel.reshape(16,3,24,3).mean(axis=(1,3))
    return np.concatenate([grid.ravel(), pixel.mean(0), pixel.mean(1),
                           pixel.std(0), pixel.std(1), [np.log(crop.width/crop.height)]])


def perturbed(image):
    margin = max(2, min(image.size)//12)
    return ImageOps.expand(ImageEnhance.Contrast(image.convert("RGB")).enhance(.78), border=margin, fill="white")


class PictureGate:
    def __init__(self, path=GATE):
        state = json.loads(Path(path).read_bytes())
        self.coefficients = np.asarray(state["coefficients"])
        self.intercept = float(state["intercept"])
        self.constant = state["constant"]

    def choose(self, images):
        if not images:
            return 1.
        if self.constant is not None:
            return float(self.constant)
        x = np.mean([layout(image) for image in images], axis=0)
        return 1. if x @ self.coefficients + self.intercept > 0 else .5


class RequestProjection(nn.Module):
    def __init__(self, fitted):
        super().__init__()
        self.original = fitted.original
        self.down = fitted.down
        self.up = fitted.up

    def forward(self, hidden):
        if _strength.get() == 1.:
            return self.original(hidden) + self.up(self.down(hidden.float())).to(hidden.dtype)
        delta = F.linear(self.down(hidden.float()), self.up.weight * .5)
        return self.original(hidden) + delta.to(hidden.dtype)


class AdaptiveBridgeChat(VisionBridgeChat):
    def __init__(self, device, checkpoint, gate_path=GATE):
        super().__init__(device, checkpoint=checkpoint)
        self.gate = PictureGate(gate_path)
        mergers = self.model.model.visual
        for merger in [mergers.merger, *mergers.deepstack_merger_list]:
            # Reuse the exact fitted projections, without allocating another decoder.
            projection = merger.linear_fc2
            if type(projection) is not ResidualProjection:
                raise TypeError("Expected the original fitted image projection")
            merger.linear_fc2 = RequestProjection(projection)

    @staticmethod
    @contextmanager
    def strength_scope(value):
        if value not in (.5, 1.):
            raise ValueError("Unsupported fitted strength")
        token = _strength.set(value)
        try:
            yield
        finally:
            _strength.reset(token)

    def generate(self, turns, images=(), limit=160, pixels=False):
        strength = self.gate.choose(images)
        with self.strength_scope(strength):
            result = super().generate(turns, images, limit, pixels)
        return dict(**result, visual_strength=strength)
