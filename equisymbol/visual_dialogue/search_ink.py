"""Use glyphs as a visual query on the full-resolution source. No OCR step."""

from __future__ import annotations
from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from . import word_vision as net, glyph_query as g

MODEL = Path("models/glyph-stream/glyph-reentry")
SCALES = (416, 640, 1280)
PEAKS = 384
LIMIT = 0.45


def restore(tag, path, device):
    state = load_file(str(path), device="cpu")
    if any(not a.isfinite().all().item() for a in state.values()):
        raise ValueError("Nonfinite weights")
    model = net.build(tag)
    model.load_state_dict(state, strict=True)
    return (
        model.eval()
        .requires_grad_(False)
        .to(device=device, memory_format=torch.channels_last)
    )


def peaks(output, plane):
    """Return sigmoid objectness and fractional xyxy for the strongest local maxima."""
    if output.dim() != 3 or output.size(0) != output.size(1) or output.size(-1) != 5:
        raise ValueError("Expected square head")
    score = output[..., 0]
    size = score.size(0)
    x0, y0, w, h = plane
    local = F.max_pool2d(score[None], 3, 1, 1)[0] == score
    axes = torch.arange(size, device=score.device)
    x, y = torch.meshgrid(axes, axes, indexing="xy")
    off, span = net.center(output[..., 1:5])
    u = (x + off[..., 0]) * net.STRIDE - x0
    v = (y + off[..., 1]) * net.STRIDE - y0
    ok = local & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    flat = score.sigmoid().masked_fill(~ok, -1.0).flatten()
    ind = torch.argsort(flat, descending=True, stable=True)[:PEAKS]
    a = (u / w).flatten()[ind]
    b = (v / h).flatten()[ind]
    dx, dy = (span.view(-1, 2)[ind] * (net.STRIDE / 2)).unbind(1)
    return torch.stack((flat[ind], a - dx / w, b - dy / h, a + dx / w, b + dy / h), 1)


def bank(fields, size):
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("Invalid photo")
    values = np.concatenate(fields)
    if not np.isfinite(values).all():
        raise FloatingPointError("Invalid page response")
    values = values[values[:, 0] >= 0]
    order = np.argsort(-values[:, 0], kind="stable")
    score = values[order, 0].astype(np.float64)
    boxes = np.rint(
        values[order, 1:].astype(np.float64).clip(0.0, 1.0) * np.tile(size, 2)
    ).astype(np.int64)
    side = boxes[:, 2:] - boxes[:, :2]
    area = side.prod(1)
    current = np.flatnonzero((side > 0).all(1))
    ids = []
    while len(current) > 0 and len(ids) < g.COUNT:
        i = current[0]
        ids.append(i)
        rest = current[1:]
        a = np.maximum(boxes[rest, :2], boxes[i, :2])
        b = np.minimum(boxes[rest, 2:], boxes[i, 2:])
        intersection = (b - a).clip(0).prod(1)
        union = area[rest] + area[i] - intersection
        current = rest[intersection <= LIMIT * union]
    if not ids:
        return np.array([[0, 0, *size]], np.int64), np.zeros(1)
    return boxes[ids], score[ids]


def log_map(boxes, size, mass, atoms):
    b = np.asarray(boxes, np.float64) / np.tile(size, 2)
    if not (
        mass.ndim == 1
        and atoms.shape == (len(mass), 4)
        and np.all((atoms >= 0) & (atoms <= 1))
        and np.all(mass >= 0)
        and math.isclose(mass.sum(), 1.0, abs_tol=1.0e-8)
    ):
        raise ValueError("Invalid map")

    def points(c):
        return 0.5 * (c[:, :2] + c[:, 2:]), c[:, 2:] - c[:, :2]

    u, w = points(atoms)
    v, h = points(b)
    if np.any(w < 0) or np.any(h <= 0):
        raise ValueError("Negative spans")
    delta = 2.0 * np.abs(v[:, None] - u) / (h[:, None] + w + 0.04)
    shape = 0.45 * np.abs(np.log((h[:, None] + 0.012) / (w + 0.012)))
    return np.log(0.001 + (np.exp(-2 * (delta + shape).sum(2)) * mass).sum(1))


def affinity(index, cue):
    return (
        np.zeros(len(index))
        if cue is None
        else (np.asarray(index, np.float64) * np.asarray(cue, np.float64)).sum(1)
    )


def scores(confidence, similarity, location=None, partner=None):
    image = 1.5 * np.log(np.maximum(confidence, 1.0e-8))
    parts = dict(image=image, reply=image + 16.0 * similarity)
    if location is not None:
        with_map = image + 1.35 * location
        parts.update(map=with_map, combined=with_map + 16.0 * similarity)
        if partner is not None:
            parts["transferred"] = with_map + 16.0 * partner
    if not all(
        np.isfinite(row).all() and row.shape == image.shape for row in parts.values()
    ):
        raise ValueError("Nonfinite scores")
    return parts


@dataclass(frozen=True)
class Photograph:
    size: tuple[int, int]
    boxes: np.ndarray
    confidence: np.ndarray
    codes: np.ndarray

    def choice(self, q, field=None, partner=None):
        g = affinity(self.codes, q)
        other = None if partner is None else affinity(self.codes, partner)
        location = None if field is None else log_map(self.boxes, self.size, *field)
        return scores(self.confidence, g, location, other)

    def locate(self, q, field=None):
        a = self.choice(q, field)
        j = int(np.argmax(a["reply" if field is None else "combined"]))
        return self.boxes[j].tolist(), j


class Search:
    def __init__(self, detector, matcher, device):
        self.detector = detector
        self.matcher = matcher
        self.device = device

    @classmethod
    def load(cls, root=MODEL, device="cpu"):
        device = torch.device(device)
        return cls(
            *(
                restore(k, Path(root) / (k + ".safetensors"), device)
                for k in ("detector", "matcher")
            ),
            device,
        )

    @torch.inference_mode()
    def embed(self, tiles):
        x = np.stack(tiles)
        if x.dtype != np.uint8 or x.shape[1:] != (g.H, g.W):
            raise ValueError("Invalid strips")
        value = self.matcher(torch.as_tensor(x, device=self.device).unsqueeze(1))
        out = value.cpu().numpy()
        if not np.isfinite(out).all() or not np.allclose(
            np.linalg.norm(out, axis=1), 1, atol=1e-5
        ):
            raise FloatingPointError("Invalid embedding")
        return out

    def query(self, strip):
        tile = g.marks(strip)
        return None if tile is None else self.embed([tile])[0]

    @torch.inference_mode()
    def inspect(self, photo):
        x = g.gray(photo)
        fields = []
        for side in SCALES:
            view, plane = g.view(x, side)
            out = self.detector(torch.as_tensor(view, device=self.device)[None, None])[
                0
            ]
            fields.append(peaks(out, plane).cpu().numpy())
        boxes, confidence = bank(fields, photo.size)
        codes = self.embed([g.word(x, box) for box in boxes])
        return Photograph(photo.size, boxes, confidence, codes)
