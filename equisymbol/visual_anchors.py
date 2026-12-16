"""Use the supplied question as a temporary visual alphabet for a page.

The camera has no spelling, character codes or stored glyphs. It detects
centres and predicts the appearance of a single isolated glyph in a joint
space. Linked cells can share their *input* exemplar in a reader's working
view. The source view always consists of actual adjacent crops.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from radial.ilm import line_boxes as cuts
from radial.ilm.line_geometry import HEIGHT
from radial.ilm.language import Tape
from radial.ilm.paper import photo
from radial.stream_folio import Folio, Glyph, LIMIT, PIXELS
from radial.stream_scroll_input import Document
from radial.stream_thumbnail import Thumbnail
from .lines import measure, MAX_CELLS, _packed


DIM = 32
CHANNELS = 48
PARAMETERS = 18870


def block(inputs, outputs, kernel=3, stride=1, groups=1, pad=1, activation=True):
    op = [
        nn.Conv2d(inputs, outputs, kernel, stride, pad, bias=False, groups=groups),
        nn.BatchNorm2d(outputs),
    ]
    if activation:
        op.append(nn.SiLU())
    return nn.Sequential(*op)


class Camera(nn.Module):
    """Tied 1D residual mixing over two-pixel columns plus an independent mark encoder."""

    def __init__(self):
        super().__init__()
        self.scan = nn.Sequential(
            block(1, 16, stride=2),
            block(16, 16, stride=(2, 1)),
            block(16, 32, stride=(2, 1), groups=4),
            block(32, 32, stride=(2, 1), groups=32),
            block(32, 40, kernel=1, pad=0),
            block(40, CHANNELS, kernel=(2, 1), pad=0, groups=2),
        )
        self.context = nn.Sequential(
            block(CHANNELS, CHANNELS, kernel=(1, 3), groups=4, pad=(0, 1)),
            block(CHANNELS, CHANNELS, kernel=1, pad=0, activation=False),
        )
        nn.init.constant_(self.context[-1][-1].weight, 0.25)
        self.locate = nn.Conv2d(CHANNELS, 4, 1)
        with torch.no_grad():
            self.locate.bias.copy_(torch.tensor([-2.0, 0.0, 0.0, -1.0]))
        self.key = nn.Linear(CHANNELS, DIM, bias=False)
        self.anchor = nn.Sequential(
            nn.PixelUnshuffle(2),
            block(4, 16, stride=2),
            block(16, 24, stride=2, groups=2),
            nn.Flatten(1),
            nn.Linear(96, DIM, bias=False),
        )
        self.temperature = nn.Parameter(torch.tensor(3.0))
        self.offset = nn.Parameter(torch.tensor(-8.0))
        assert sum(p.numel() for p in self.parameters()) == PARAMETERS

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != HEIGHT or x.shape[-1] % 2 or x.shape[-1] == 0:
            raise ValueError("Need complete even-width bands of positive ink")
        x = self.scan(x[:, None])
        for _ in range(3):
            x = F.silu(x + self.context(x))
        return self.locate(x).squeeze(2).transpose(1, 2), x.squeeze(2).transpose(1, 2)

    def encode(self, thumbnails):
        if thumbnails.ndim != 2 or thumbnails.shape[-1] != 256:
            raise ValueError("One thumbnail for each proposed anchor")
        return F.normalize(self.anchor(thumbnails.reshape(-1, 1, 16, 16)).float(), dim=-1)

    def predict(self, features):
        return F.normalize(self.key(features).float(), dim=-1)

    def compare(self, marks, anchors):
        """Binary log odds for a visual match, independent of the other anchors."""
        with torch.autocast(device_type=marks.device.type, enabled=False):
            dots = marks.float() @ anchors.float().T
            return self.temperature.float().clamp(max=4.6).exp() * dots + self.offset.float()


def load(path, *, checksum, device="cpu"):
    from safetensors.torch import load as decode

    binary = Path(path).read_bytes()
    if sha256(binary).hexdigest() != checksum:
        raise ValueError("Wrong question camera checksum")
    net = Camera()
    net.load_state_dict(decode(binary), strict=True)
    return net.to(device=device, memory_format=torch.channels_last).eval().requires_grad_(False)


@dataclass(frozen=True)
class Scan:
    original: Tape
    field: torch.Tensor
    spaces: tuple[bool, ...]

    def __post_init__(self):
        if (
            not len(self.original)
            or len(self.original) != len(self.spaces)
            or self.field.shape != (len(self.original), DIM)
        ):
            raise ValueError("Expected one descriptor per crop")


@dataclass(frozen=True)
class Reading:
    original: Tape
    working: Tape
    assignment: tuple[int | None, ...]
    confidence: tuple[float, ...]

    def __post_init__(self):
        if not len(self.original) == len(self.working) == len(self.assignment) == len(self.confidence):
            raise ValueError("Misaligned working glyphs and original ink")

    def __len__(self):
        return len(self.original)

    def scene(self):
        """Anonymous raw and working pictures, aligned by the detected ordinals."""
        from .scene import Scene

        return Scene(self.original, self.working, (None,) * len(self))


class QuestionCamera:
    def __init__(self, model, *, compiled=None):
        if (
            not isinstance(model, Camera)
            or model.training
            or any(p.requires_grad for p in model.parameters())
        ):
            raise ValueError("Supply a frozen question camera")
        self.net = model
        self.sensor = Thumbnail(compiled=compiled)
        self.device = next(model.parameters()).device

    @classmethod
    def load(cls, path, *, checksum, device="cpu", compiled=None):
        return cls(load(path, checksum=checksum, device=device), compiled=compiled)

    @torch.inference_mode()
    def locate(self, source):
        im = photo(source)
        image = sha256(im.tobytes()).hexdigest()
        ink, bands = measure(im)
        # Equal-length lines can share the same exact boundary conditions.
        groups = {}
        for pos, band in enumerate(bands):
            groups.setdefault(band.picture.width, []).append(pos)
        strokes = {}
        n = 0
        for width, indices in groups.items():
            step = max(1, min(32, 32768 // width))
            for offset in range(0, len(indices), step):
                subset = indices[offset : offset + step]
                block = np.stack([np.asarray(bands[i].picture) for i in subset])
                x = torch.as_tensor(block, device=self.device, dtype=torch.float32) / 255
                centers, features = self.net(x)
                for j, (i, lines) in enumerate(zip(subset, centers.cpu().numpy(), strict=True)):
                    points = cuts.centers(lines)
                    if not points:
                        continue
                    n += len(points)
                    if n > MAX_CELLS:
                        raise ValueError("Too many recovered cells")
                    boxes = cuts.boxes(bands[i], points, ink)
                    strokes[i] = (boxes, points, features[j, [p.index for p in points]])
        if n == 0:
            raise ValueError("No glyphs detected")

        total = sum((d - b) * (c - a) for rects, _, _ in strokes.values() for a, b, c, d in rects)
        if total > 2 * PIXELS:
            raise ValueError("Excessive total area")
        pieces = []
        cells = []
        gaps = []
        local = []
        for line in sorted(strokes):
            rects, point, feat = strokes[line]
            gaps.extend(bool(p.space > 0.5) for p in point)
            local.append(feat)
            for j in range(0, len(rects), LIMIT):
                left = len(cells)
                boxes = rects[j : j + LIMIT]
                segment = Folio(tuple(Glyph.from_image(im.crop(r)) for r in boxes))
                cells.extend(segment.cells)
                pieces.append(
                    dict(
                        kind="image",
                        original=0,
                        start=left,
                        stop=len(cells),
                        boxes=boxes,
                        origins=list(range(left, len(cells))),
                        source=image,
                        visual=segment.fingerprint,
                        line=line,
                        mode="lines",
                        size=im.size,
                        preview=im.size,
                        tilt=0.0,
                        view="centers",
                    )
                )
        raw = Tape(Document(tuple(cells), tuple(pieces), (None,) * n))
        return Scan(raw, self.net.predict(torch.cat(local)), tuple(gaps))

    @torch.inference_mode()
    def match(self, scan, question=None):
        """Link at most one question occurrence to each crop, retaining unknown ink.

        Pass None when withholding the question. No question-dependent operation
        is then executed, including provision of a space from the query.
        """
        if not isinstance(scan, Scan) or scan.field.device != self.device:
            raise ValueError("Supply the visual field on this camera's device")
        n = len(scan.original)
        if question is None:
            return Reading(scan.original, scan.original, (None,) * n, (0.0,) * n)
        if not isinstance(question, Folio) or not 0 < len(question) < 960:
            raise ValueError("Supply one question as a glyph stream")
        # The first occurrence resolves exact pixel duplicates deterministically.
        q = question.strip_labels()
        first = {}
        for j, g in enumerate(q.cells):
            first.setdefault((g.width, g.height, g.rgba), j)
        columns = np.fromiter(first.values(), dtype=np.int32)
        tiles = tuple(q.cells[j] for j in first.values())
        thumbs = torch.as_tensor(self.sensor(tiles), device=self.device, dtype=torch.float32) / 255
        gap = thumbs.amax(-1) == 0
        features = self.net.encode(thumbs)
        confidence = []
        ix = []
        for i in range(0, n, 1024):
            score = self.net.compare(scan.field[i : i + 1024], features)
            spaces = torch.as_tensor(scan.spaces[i : i + 1024], device=self.device, dtype=torch.bool)
            score = score.masked_fill(spaces[:, None] != gap[None, :], -torch.inf)
            best, winner = score.max(dim=1)
            confidence.append(best.sigmoid())
            ix.append(winner)
        prob = torch.cat(confidence).cpu().tolist()
        where = columns[torch.cat(ix).cpu().numpy()].tolist()
        if not np.isfinite(prob).all():
            raise ArithmeticError("Nonfinite predicted agreement")
        found = tuple(j if p > 0.5 else None for j, p in zip(where, prob, strict=True))
        linked = tuple(
            raw if j is None else q.cells[j] for raw, j in zip(scan.original.cells, found, strict=True)
        )
        return Reading(scan.original, _packed(linked), found, tuple(prob))

    def observe(self, source, question=None):
        return self.match(self.locate(source), question)
