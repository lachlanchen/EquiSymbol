"""Read a visual quotation by anticipating an unknown answer's spatial distribution."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import (
    conditional_ink as field,
    conditional_map as optical,
    surround_reading as scene,
)

ROOT = Path("models/glyph-stream/latent-return")
ARMS = ("predict", "reverse", "direct", "other", "no_scene")
SIDE = 16
GROUPS = SIDE**2
WIDTH = 128
FINE = 5
EXTRA = 8
LOCAL = WIDTH * 2 + EXTRA
SEED = 1200464
RAW_TO_GROUP = (np.arange(field.SITES) // field.GRID // FINE) * SIDE + np.arange(
    field.SITES
) % field.GRID // FINE


def chunks(v):
    """Row-major cells, then row-major sites within cells."""
    n = len(v)
    rest = v.shape[2:]
    return (
        v.reshape(n, SIDE, FINE, SIDE, FINE, -1)
        .transpose(2, 3)
        .reshape(n, GROUPS, FINE**2, *rest)
    )


def scene_pixels(grey, colour):
    if (
        grey.ndim != 4
        or grey.shape[1:] != (1, 640, 640)
        or colour.shape != (len(grey), 2, 160, 160)
    ):
        raise ValueError(
            "A letterboxed luminance plane and paired chroma planes are required"
        )
    y = grey.float()
    cr, cb = F.interpolate(colour.float() - 128, scale_factor=4, mode="nearest").chunk(
        2, 1
    )
    rgb = torch.cat((y + 1.403 * cr, y - 0.714 * cr - 0.344 * cb, y + 1.773 * cb), 1)
    x = F.interpolate(
        rgb, (scene.SIDE, scene.SIDE), mode="bilinear", align_corners=False
    )
    return x.clamp_(0, 255).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def context(dino, grey, colour):
    pixels = scene_pixels(grey, colour)
    data = scene.grid(dino, pixels)
    return (
        data.view(len(pixels), SIDE, 2, SIDE, 2, scene.D)
        .mean((2, 4))
        .reshape(len(pixels), GROUPS, scene.D)
        .half()
    )


class Reading(NamedTuple):
    local: torch.Tensor
    direction: torch.Tensor
    offset: torch.Tensor
    valid: torch.Tensor


def precompute(page, question):
    """Within-cell optical statistics computed solely from the two visible images."""
    mask = chunks(page.valid)
    keep = mask.any(2)
    scores = chunks(page.blank + question.delta).masked_fill(~mask, -torch.inf)
    safe = torch.where(keep[..., None], scores, 0.0)
    r = safe.softmax(2).masked_fill(~mask, 0.0)
    normal = safe.logsumexp(2).masked_fill(~keep, 0.0)
    scale = torch.cat(
        (
            page.center / (field.GRID / 2) - 1,
            page.span.log() / 4,
            page.blank.unsqueeze(2) / 8,
            question.delta.unsqueeze(2) / 8,
        ),
        2,
    )
    v = chunks(torch.cat((page.key, page.mark, scale), -1))
    pooled = (r.unsqueeze(-1) * v).sum(2)
    extra = torch.stack((safe.amax(2), normal), dim=2) / 8
    local = torch.cat((pooled, extra), 2)
    return Reading(local.half(), question.direction.half(), normal.float(), keep)


def positions():
    grid = field.lattice(SIDE) / float(SIDE / 2) - 1
    return torch.cat((grid, grid.square()), 2)


class Head(nn.Module):
    """Predict a log correction common to every eligible position within a cell."""

    def __init__(self):
        super().__init__()
        self.register_buffer("pos", positions(), persistent=False)
        self.local = nn.Linear(LOCAL + 4, WIDTH)
        self.project = nn.Linear(scene.D, WIDTH, bias=False)
        self.contrast = nn.Linear(WIDTH, WIDTH, bias=False)
        self.fused = nn.LayerNorm(WIDTH)
        self.ask = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH))
        self.out = nn.Sequential(
            nn.Linear(WIDTH * 3, 192), nn.GELU(), nn.Dropout(0.15), nn.Linear(192, 1)
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, local, question, patches, *, no_scene=False, rotate=False):
        n = len(local)
        if (
            local.shape[1:] != (GROUPS, LOCAL)
            or question.shape != (n, WIDTH)
            or patches.shape != (n, GROUPS, scene.D)
        ):
            raise ValueError("Incorrect physical observation shape")
        if rotate:
            patches = patches.flip(1)
        if no_scene:
            patches = torch.zeros_like(patches)
        f = self.project(patches.float())
        v = f.reshape(n, SIDE, SIDE, WIDTH).permute(0, 3, 1, 2)
        avg = F.avg_pool2d(v, 3, stride=1, padding=1, count_include_pad=False)
        diff = (v - avg).permute(0, 2, 3, 1).reshape(n, GROUPS, WIDTH)
        inner = self.local(torch.cat((local.float(), self.pos.expand(n, -1, -1)), 2))
        h = self.fused(inner + f + self.contrast(diff))
        q = self.ask(question.float()).unsqueeze(1).expand(-1, GROUPS, -1)
        return self.out(torch.cat((h, q, h * q), 2)).squeeze(-1).float()


def nametag(name):
    if name not in ARMS:
        raise ValueError("Unrecognised intervention")
    return ROOT / (name + ".safetensors")


def head(name="predict", device="cpu", sha=None):
    from safetensors.torch import load as decode

    raw = nametag(name).read_bytes()
    if sha and sha256(raw).hexdigest() != sha:
        raise ValueError("Incorrect prediction weights")
    state = decode(raw)
    if not all(
        x.dtype == torch.float32 and torch.isfinite(x).all().item()
        for x in state.values()
    ):
        raise ValueError("Invalid fitted values")
    net = Head()
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False).to(device)


def representatives(ids, q):
    """First maximum before the cell correction. Return indices into the visible grid."""
    if (
        q.ndim != 1
        or q.shape != ids.shape
        or len(ids) == 0
        or ids.min() < 0
        or ids.max() >= field.SITES
        or np.any(ids[1:] <= ids[:-1])
        or not np.isfinite(q).all()
    ):
        raise ValueError("Expected finite scores in strict raster order")
    groups = RAW_TO_GROUP[ids]
    top = np.full(GROUPS, -np.inf)
    np.maximum.at(top, groups, q)
    matches = np.flatnonzero(q == top[groups])
    first = np.full(GROUPS, len(ids), np.int64)
    np.minimum.at(first, groups[matches], matches)
    return np.sort(first[first != len(ids)])


def choose(ids, q, delta):
    """One maximum per cell suffices over the reals. Resolve rounded ties in raster order."""
    if delta.shape != (GROUPS,) or not np.isfinite(delta).all():
        raise ValueError("Incorrect correction field")
    q = np.asarray(q, np.float64)
    ix = representatives(ids, q)
    groups = RAW_TO_GROUP[ids]
    v = q[ix] + delta[groups[ix]].astype(np.float64)
    a = int(v.argmax())
    best = int(ix[a])
    # Among winning cells a smaller local value may round to the same final sum.
    earlier = (np.isin(groups[:best], groups[ix[v == v[a]]])).nonzero()[0]
    if len(earlier):
        tied = earlier[q[earlier] + delta[groups[earlier]].astype(np.float64) == v[a]]
        if len(tied):
            return int(tied[0]), True
    return best, False


class Photo(NamedTuple):
    page: optical.Scene
    patches: torch.Tensor


class Demand(NamedTuple):
    tile: np.ndarray
    seen: Reading
    scores: np.ndarray
    change: np.ndarray


@torch.inference_mode()
def inspect(eye, dino, photo):
    if photo.mode != "RGB":
        raise ValueError("Supply the photographic RGB pixels")
    inputs = optical.inspect(eye, photo)
    grey, colour, frame = field.photograph(optical.plane(photo))
    if not np.array_equal(frame, inputs.frame):
        raise ArithmeticError("Inconsistent scene coordinates")
    device = eye.sites.device
    patches = context(
        dino,
        torch.as_tensor(grey, device=device)[None],
        torch.as_tensor(colour, device=device)[None],
    )
    return Photo(inputs, patches)


@torch.inference_mode()
def ask(eye, photo, strip):
    tile = field.cue(field.question(strip), field.QWIDTH)
    image = torch.as_tensor(tile, device=eye.sites.device)[None]
    field_q = eye.observe(photo.page.visual, image, "question")
    delta = field_q.delta[0].cpu().numpy()[photo.page.ids]
    q = photo.page.blank.astype(np.float64) + delta
    return Demand(tile, precompute(photo.page.visual, field_q), q, delta)


@torch.inference_mode()
def predict(net, photo, query, *, no_scene=False, rotate=False):
    seen = query.seen
    val = net(
        seen.local, seen.direction, photo.patches, no_scene=no_scene, rotate=rotate
    )
    return val[0].cpu().numpy()


def quotation(photo, fieldmap, query, change):
    plane = fieldmap.page
    if photo.size != plane.size:
        raise ValueError("Expected the same photograph")
    i, fallback = choose(plane.ids, query.scores, change)
    box = tuple(map(int, plane.boxes[i]))
    return dict(
        box=box,
        site=int(plane.ids[i]),
        choice=i,
        pixels=photo.crop(box),
        rounded_tie=fallback,
    )


class Reader:
    def __init__(self, eye, dino, net):
        self.eye, self.dino, self.net = eye, dino, net

    @classmethod
    def load(cls, device="cpu", *, eye_sha=None, sha=None, dino_root=scene.SOURCE):
        return cls(
            field.load(device=device, sha=eye_sha),
            scene.load(device, dino_root),
            head("predict", device, sha),
        )

    def inspect(self, pixels):
        return inspect(self.eye, self.dino, pixels)

    def read(self, pixels, strip):
        return self._answer(pixels, self.inspect(pixels), strip)

    def _answer(self, pixels, observation, strip):
        q = ask(self.eye, observation, strip)
        delta = predict(self.net, observation, q)
        return quotation(pixels, observation, q, delta)

    def open_page(self, pixels):
        original = pixels.copy()
        cache = self.inspect(original)
        return lambda strip: self._answer(original, cache, strip)
