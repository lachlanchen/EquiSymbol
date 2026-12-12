"""Locate small signs on an unmarked rubbing and expose their exact source rectangles."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from safetensors.torch import load

from radial.stream_locator import Locator, Spot, suppress, STRIDE, MINIMUM, line_order, surface
from radial.stream_capture import clipped
from radial.stream_folio import size_ok, Folio

LEVELS = (512, 768)


def plane(image, level):
    if level not in LEVELS or not isinstance(image, Image.Image) or not size_ok(*image.size):
        raise ValueError("Unusable photograph or scale")
    w, h = image.size
    ratio = level / max(w, h)
    a, b = max(1, round(ratio * w)), max(1, round(ratio * h))
    left, top = (level - a) // 2, (level - b) // 2
    box = Image.new("L", (level, level), 255)
    box.paste(image.convert("L").resize((a, b), Image.Resampling.BILINEAR), (left, top))
    return np.asarray(box), (left, top, a, b, w, h)


def decode(peak, geometry):
    left, top, a, b, w, h = geometry
    x, y, score, dl, t, r, d = map(float, peak)
    x = (x + 0.5) * STRIDE - left
    y = (y + 0.5) * STRIDE - top
    if x < 0 or y < 0 or x >= a or y >= b or min(dl + r, t + d) < 4:
        return
    box = clipped(((x - dl) * w / a, (y - t) * h / b, (x + r) * w / a, (y + d) * h / b), w, h)
    if min(box[2] - box[0], box[3] - box[1]) >= 3:
        return Spot(box, score)


def merge(*levels):
    all_spots = [s for items in levels for s in items]
    winners = suppress([s.box for s in all_spots], [s.score for s in all_spots])
    return tuple(all_spots[i] for i in winners)


@torch.inference_mode()
def candidates(net, pictures, level):
    if net.training or not 1 <= len(pictures) <= 16:
        raise ValueError("Require an inference network and up to sixteen photographs")
    arrays, geometry = zip(*(plane(im, level) for im in pictures))
    x = torch.as_tensor(np.stack(arrays)[:, None], device=next(net.parameters()).device)
    heat, dist, q = net(x)
    score = torch.sigmoid(heat) * torch.sigmoid(q)
    peaks = (score >= MINIMUM) & (score == F.max_pool2d(score, 3, 1, 1))
    n, y, x = torch.where(peaks[:, 0])
    coords = torch.stack(
        (n.float(), x.float(), y.float(), score[n, 0, y, x], *dist[n, :, y, x].unbind(1)), dim=-1
    )
    output = [[] for _ in pictures]
    for idx, *record in coords.cpu().numpy():
        spot = decode(record, geometry[int(idx)])
        if spot:
            output[int(idx)].append(spot)
    return output


def admits(spots):
    return len(spots) >= 3 and sum(s.score >= 0.22 for s in spots) >= 2


@dataclass(frozen=True)
class Inspection:
    spots: tuple[Spot, ...]
    glyphs: Folio
    accepted: bool


class RubbingCamera:
    def __init__(self, net, levels, cut):
        if net.training or tuple(levels) not in ((512,), (768,), LEVELS) or not 0.05 <= cut <= 0.65:
            raise ValueError("Invalid camera")
        self.net = net
        self.levels = tuple(levels)
        self.cut = float(cut)

    @classmethod
    def load(cls, card, *, expected, device="cpu"):
        path = Path(card)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unexpected camera card")
        record = json.loads(raw)
        data = (path.parent / "camera.safetensors").read_bytes()
        if hashlib.sha256(data).hexdigest() != record["weights"]:
            raise ValueError("Unexpected camera state")
        model = Locator()
        model.load_state_dict(load(data))
        model.eval().to(device=device, memory_format=torch.channels_last)
        return cls(model, record["levels"], record["cut"])

    def locate(self, pictures):
        buckets = [candidates(self.net, pictures, level) for level in self.levels]
        return [
            line_order(s for s in merge(*sources) if s.score >= self.cut)
            for sources in zip(*buckets, strict=True)
        ]

    def inspect(self, image):
        if not isinstance(image, Image.Image) or not size_ok(*image.size):
            raise ValueError("Require a bounded image")
        rgb = ImageOps.exif_transpose(image)
        spots = self.locate([rgb])[0]
        return Inspection(spots, surface(rgb, spots), admits(spots))
