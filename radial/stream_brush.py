"""One visual object, an optional coded reading and an editable balanced field.

The object survives whatever the classifier decides. A classifier suggestion
belongs to a particular camera observation. It never mutates an imported glyph.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import math

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from radial.glyph_line import conv, Residual
from radial.glyph_pixels import ink_field
from radial.glyph_sign import center
from radial.stream_factor_code import Factors
from radial.stream_field import walsh
from radial.stream_folio import Glyph, Folio, size_ok


WIDTHS = (32, 64, 128)
GROUP = 13
SCALE = 32.0
FORMAT = "equisymbol-ink-reading/1"


class Brush(nn.Module):
    def __init__(self, classes, width=128):
        super().__init__()
        if not (2 <= classes <= 65536 and width in WIDTHS):
            raise ValueError("Class or feature dimension")
        self.width = width
        self.stem = nn.Sequential(
            conv(1, 32, (2, 2)),
            Residual(32),
            Residual(32),
            conv(32, 64, (2, 2)),
            Residual(64),
            Residual(64),
            conv(64, 96, (2, 2)),
            Residual(96),
            Residual(96),
            Residual(96),
            conv(96, 128, (2, 2)),
            Residual(128),
            Residual(128),
        )
        self.style = nn.Linear(128, GROUP + 1)
        self.feature = nn.Linear(128 * 9, width, bias=False)
        self.scale = nn.BatchNorm1d(width)
        self.names = nn.Parameter(torch.randn(classes, width) * 0.04)

    def features(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 48, 48):
            raise ValueError("Expected N x 1 x 48 x 48")
        a = self.stem((x - 0.18) * 3.0)
        return self.scale(self.feature(a.flatten(1))).float(), self.style(a.mean((-2, -1))).float()

    def logits(self, value, width=None):
        w = self.width if width is None else width
        if w not in WIDTHS or w > self.width:
            raise ValueError("Unsupported prefix")
        incident = F.normalize(value[:, :w].float(), dim=1)
        prototypes = F.normalize(self.names[:, :w].float(), dim=1)
        return SCALE * F.linear(incident, prototypes)

    def forward(self, x):
        z, y = self.features(x)
        return self.logits(z).float(), y

    def compact(self, width):
        """Slice both the feature channels and normalized prototype coordinates."""
        if self.training or width not in WIDTHS or width > self.width:
            raise ValueError("Use a valid inference width")
        reduced = Brush(len(self.names), width)
        state = {}
        for name, p in self.state_dict().items():
            if name == "names":
                p = p[:, :width]
            elif name.startswith(("scale.", "feature.")) and p.ndim:
                p = p[:width]
            state[name] = p.detach()
        reduced.load_state_dict(state, strict=True)
        return reduced.eval()


def decode(letters, carrier, ids):
    """Use the received factors, including their bounded-distance checks."""
    r = carrier.recover(carrier.pack(ids))
    if r.ids != tuple(ids) or any(i or j for i, j in r.errors):
        raise ValueError("Address failed recovery")
    return [letters[i] for i in r.ids]


class Grid:
    """Apply the orthogonal code to normalized visual keys before scoring.

    The sign-opposed half of every balanced vector is implicit. This saves
    storage for a deterministic copy. The field width is the next square
    power of two. Both the analysis basis and the decoded scores are transient.
    """

    def __init__(self, model):
        if model.training:
            raise ValueError("Requires a frozen model")
        self.count = len(model.names)
        self.carrier = Factors(self.count)
        base = F.normalize(model.names.detach().cpu().double(), dim=1)
        table = F.pad(base.T, (0, self.carrier.extent - self.count))
        self.projected = walsh(table).T.contiguous()

    def scores(self, z, edit=None):
        if z.ndim != 2 or z.shape[1] != self.projected.shape[1] or not len(z):
            raise ValueError("Embedding shape")
        value = F.normalize(z.detach().cpu().double(), dim=1)
        field = SCALE * F.linear(value, self.projected)
        if edit is not None:
            field = edit(field)
        if (
            not isinstance(field, torch.Tensor)
            or field.shape != (len(z), self.carrier.extent)
            or field.dtype != torch.float64
            or field.device.type != "cpu"
            or not field.isfinite().all()
        ):
            raise ValueError("Invalid field")
        scores = walsh(field)[:, : self.count].contiguous()
        if not scores.isfinite().all():
            raise ValueError("Invalid score")
        return scores, field

    def code(self, address):
        if not isinstance(address, int) or isinstance(address, bool) or not 0 <= address < self.count:
            raise ValueError("Unknown character")
        y = self.projected.new_zeros(self.carrier.extent)
        y[address] = 1
        return walsh(y)


def confidence(logits, source):
    if source.ndim != 2 or source.shape != (len(logits), GROUP + 1):
        raise ValueError("Detector shape")
    p = logits.softmax(-1)
    detector = source.softmax(-1)[:, GROUP]
    peak, choice = p.max(-1)
    return choice, peak * (1 - detector), source.argmax(-1), detector


@dataclass(frozen=True)
class Hypothesis:
    glyph: Glyph
    text: str | None
    guesses: tuple[str, ...]
    values: tuple[float, ...]
    confidence: float
    multiple: float
    group: bool
    decision: str
    field: torch.Tensor | None = None

    @property
    def ink(self):
        return Folio((self.glyph,))

    def summary(self):
        return dict(
            text=self.text,
            guesses=self.guesses,
            probability=self.values,
            confidence=self.confidence,
            multiple=self.multiple,
            group=self.group,
            decision=self.decision,
            rgba=sha256(self.glyph.rgba).hexdigest(),
            size=[self.glyph.width, self.glyph.height],
        )


def tile(im):
    if not isinstance(im, Image.Image) or not size_ok(*im.size):
        raise ValueError("Expected a bounded image")
    if min(im.size) < 2:
        return None
    x = center(ink_field(im))
    return x[0] if x is not None else None


class Reader:
    def __init__(self, model, letters, threshold):
        if (
            model.training
            or len(letters) != len(model.names)
            or len(set(letters)) != len(letters)
            or any(not isinstance(c, str) or len(c) != 1 for c in letters)
        ):
            raise ValueError("Invalid labels")
        if threshold is not None and (not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError("Invalid threshold")
        self.letters = tuple(letters)
        self.threshold = threshold
        self.model = model
        self.grid = Grid(model)

    @classmethod
    def load(cls, receipt, expected, device="cpu"):
        base = Path(receipt)
        raw = base.read_bytes()
        if not expected or sha256(raw).hexdigest() != expected:
            raise ValueError("Unrecognized export")
        card = json.loads(raw)
        if card["format"] != FORMAT:
            raise ValueError("Wrong format")
        for name in ("names.json", "encoder.safetensors"):
            if sha256((base.parent / name).read_bytes()).hexdigest() != card["files"][name]:
                raise ValueError("Changed assets")
        letters = json.loads((base.parent / "names.json").read_bytes())
        net = Brush(len(letters), card["width"])
        net.load_state_dict(load_file(str(base.parent / "encoder.safetensors")), strict=True)
        net.requires_grad_(False).eval().to(device)
        return cls(net, letters, card["threshold"])

    @torch.inference_mode()
    def batch(self, pictures, *, edit=None, field=False):
        pictures = list(pictures)
        if not 0 < len(pictures) <= 128:
            raise ValueError("Batch size")
        planes = [tile(img) for img in pictures]
        source = [Glyph.from_image(img, method="unlabelled", box=(0, 0, *img.size)) for img in pictures]
        good = [i for i, t in enumerate(planes) if t is not None]
        result = [Hypothesis(v, None, (), (), 0.0, 0.0, False, "blank") for v in source]
        if not good:
            return result
        x = torch.from_numpy(np.stack([planes[i] for i in good])).to(self.model.names.device)
        z, style = self.model.features(x[:, None].float() / 255.0)
        values, carrier = self.grid.scores(z, edit)
        _, certainty, detector, isgroup = confidence(values, style.cpu().double())
        post = values.softmax(-1)
        top = torch.argsort(values, dim=-1, descending=True, stable=True)[:, : min(len(self.letters), 5)]
        recovered = decode(self.letters, self.grid.carrier, top.flatten().tolist())
        for u, i in enumerate(good):
            k = top.shape[1]
            group = int(detector[u]) == GROUP
            guesses = tuple(recovered[k * u : k * (u + 1)])
            accept = self.threshold is not None and not group and float(certainty[u]) >= self.threshold
            verdict = "reading" if accept else "group" if group else "uncertain"
            result[i] = Hypothesis(
                source[i],
                guesses[0] if accept else None,
                guesses,
                tuple(post[u, top[u]].tolist()),
                float(certainty[u]),
                float(isgroup[u]),
                group,
                verdict,
                carrier[u].clone() if field else None,
            )
        return result

    def read(self, im, *, edit=None, field=False):
        return self.batch([im], edit=edit, field=field)[0]
