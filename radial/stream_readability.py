"""Choose between the original sign suggestion and a lossless visual event.

The eye still proposes a character. A separate, conservative decision controls
whether that spelling is allowed to enter the reader. A negative decision
leaves the artwork available as a first-class local symbol.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F

from .glyph_pixels import ink_field
from .glyph_sign import H, PRINT, center
from .stream_folio import Glyph, Folio

OFFSETS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
TINY = 1e-30


def translated(x):
    """Translate ink without introducing wrap-around at a boundary."""
    padded = F.pad(x, (1, 1, 1, 1))
    return torch.stack(
        [padded[..., 1 - dy : 1 - dy + H, 1 - dx : 1 - dx + H] for dx, dy in OFFSETS], dim=1
    )


@dataclass(frozen=True)
class Scores:
    matrix: np.ndarray
    candidates: np.ndarray
    joint: np.ndarray
    category: np.ndarray


def descriptors(raw, era):
    """No class label, document identity, source index or class frequencies."""
    if (
        raw.ndim != 3
        or raw.shape[:2] != era.shape[:2]
        or raw.shape[1] != len(OFFSETS)
        or raw.shape[2] < 5
        or era.shape[-1] != PRINT + 2
    ):
        raise ValueError("Expected five registered views of each sign")
    raw = raw.float()
    era = era.float()
    v, top = raw.topk(5, dim=-1)
    lp = raw.log_softmax(-1)
    p = lp.exp()
    read = top[:, 0, 0]
    where = read[:, None, None].expand(-1, len(OFFSETS), 1)
    z = raw.gather(-1, where).squeeze(-1)
    mass = lp.gather(-1, where).squeeze(-1)
    conf = era.softmax(-1)
    kinds = conf[:, :, :PRINT].sum(-1)
    from_ink = conf[:, :, :PRINT].amax(-1)
    # The reference label always comes from the centred input.
    # A variant that changes the winner can have a sharp, unrelated maximum.
    runner = torch.where(top[:, :, 0] == read[:, None], v[:, :, 1], v[:, :, 0])
    gap = z - runner
    vote = (top[:, :, 0] == read[:, None]).float()
    h = -(p * lp).sum(-1)
    order = conf.argmax(-1)
    same_kind = (order == order[:, :1]).float()
    kind_uncertain = -(conf * conf.clamp_min(TINY).log()).sum(-1)
    # SMAX alone is invariant to a shift of all the logits by a constant.
    # The eye's logits are 32 times cosine, so the absolute maximum matters.
    rows = []
    for data in (z, gap, mass, mass.exp(), h, kinds, from_ink, kind_uncertain):
        rows.extend((data[:, 0], data.mean(1), data.amin(1), data.amax(1), data.std(1, unbiased=False)))
    rows.extend(
        (
            vote.mean(1),
            same_kind.mean(1),
            (raw.logsumexp(-1)).mean(1),
            v[:, 0, 0] - v[:, 0, 4],
            gap[:, 0].clamp(0, 3),
            h[:, 0].sqrt(),
            torch.log1p((1 - mass[:, 0].exp()).clamp_min(0) * 100),
        )
    )
    # Jensen-Shannon divergence among views. This distinguishes disagreement
    # in the other classes even when the top choice stays fixed.
    mean = p.mean(1)
    rows.append(-(mean * mean.clamp_min(TINY).log()).sum(-1) - h.mean(1))
    feat = torch.stack(rows, -1)
    if not torch.isfinite(feat).all():
        raise ValueError("Non-finite character evidence")
    return Scores(
        feat.cpu().double().numpy(),
        read.cpu().numpy(),
        (mass[:, 0].exp() * kinds[:, 0]).cpu().double().numpy(),
        order[:, 0].cpu().numpy(),
    )


@torch.inference_mode()
def measure(encoder, tiles):
    if encoder.training:
        raise ValueError("Use a fixed evaluation eye")
    x = torch.as_tensor(tiles, device=next(encoder.parameters()).device)
    if x.ndim != 3 or x.shape[1:] != (H, H) or len(x) == 0 or x.dtype != torch.uint8:
        raise ValueError("Expected a batch of centred 48px ink tiles")
    b = len(x)
    char, kind = encoder(translated(x[:, None].float() / 255.0).flatten(0, 1))
    return descriptors(char.reshape(b, len(OFFSETS), -1), kind.reshape(b, len(OFFSETS), -1))


@dataclass(frozen=True)
class Decision:
    accept: bool
    score: float
    threshold: float | None
    stable: bool


def unlabelled(image):
    """Preserve even blank margins and the original alpha channel."""
    return Folio((Glyph.from_image(image, method="unlabelled", box=(0, 0, *image.size)),))


class Selective:
    def __init__(self, spec, mode="learned"):
        if mode not in ("probability", "learned"):
            raise ValueError("Unknown confidence mode")
        self.mode = mode
        self.coeff = np.asarray(spec["coefficient"], np.float64)
        self.intercept = float(spec["intercept"])
        self.cut = spec["cuts"][mode]
        if (
            self.coeff.shape != (48,)
            or not np.isfinite(self.coeff).all()
            or not np.isfinite(self.intercept)
        ):
            raise ValueError("Invalid confidence weights")
        if self.cut is not None and not 0 <= self.cut <= 1:
            raise ValueError("Invalid decision threshold")

    @classmethod
    def load(cls, path, expected, mode="learned"):
        raw = Path(path).read_bytes()
        if not expected or sha256(raw).hexdigest() != expected:
            raise ValueError("Wrong version of the confidence layer")
        return cls(json.loads(raw), mode)

    def scores(self, features):
        if self.mode == "probability":
            return features.joint
        z = features.matrix @ self.coeff + self.intercept
        return np.exp(-np.logaddexp(0.0, -z))

    def decide(self, eye, ink, prediction):
        """Apply only to an already accepted SignReader prediction."""
        if self.mode == "probability":
            score, stable = prediction.score, True
        else:
            item = center(ink)
            if item is None:
                return Decision(False, 0.0, self.cut, False)
            x = measure(eye.encoder, item[0][None])
            score = float(self.scores(x)[0])
            stable = eye.letters[int(x.candidates[0])] == prediction.prediction
        return Decision(
            bool(stable and self.cut is not None and score >= self.cut),
            float(score),
            self.cut,
            bool(stable),
        )

    def review(self, eye, source, prediction):
        decision = self.decide(eye, ink_field(source), prediction)
        return decision, None if decision.accept else unlabelled(source)
