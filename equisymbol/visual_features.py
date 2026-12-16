"""Learn line centers and project their appearance into a fixed reader's visual space.

The table is a function of original pictures and the frozen reader. It contains no
trainable word rows. Return the actual cited ink even when a reference is available.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from math import log, sqrt
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.torch import load
import torch
from torch import nn
from torch.nn import functional as F

from radial.ilm import line_boxes as cuts
from radial.ilm.paper import BookInput, photo
from radial.ilm.language import Tape
from radial.stream_folio import Folio, Glyph, LIMIT, PIXELS
from radial.stream_scroll_input import Document

from .context_reader import optical
from .lines import Decision, Reading, measure, MAX_CELLS
from .optics import press


ARMS = ("joint", "blocked", "rotated")
SPAN = 160
KEY = 256
MAX_VECTORS = 1024
MIN_POSTERIOR = 0.5
LIMIT_PARAMS = 790000
PARAMETERS = 671813


def conv(n, m, k, s=1, p=0, *, last=False):
    ops = [nn.Conv2d(n, m, k, s, p, bias=False), nn.BatchNorm2d(m)]
    if not last:
        ops.append(nn.SiLU())
    return nn.Sequential(*ops)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            conv(SPAN, 128, (1, 3), p=(0, 1)), conv(128, SPAN, (1, 3), p=(0, 1), last=True)
        )
        nn.init.constant_(self.body[-1][-1].weight, 0.25)

    def forward(self, x):
        return F.silu(self.body(x) + x)


class Camera(nn.Module):
    """Predict centers on a two-pixel lattice and visual keys at requested centers."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            conv(1, 32, 3, 2, 1),
            conv(32, 48, 3, (2, 1), 1),
            conv(48, 64, 3, (2, 1), 1),
            conv(64, 96, 3, (2, 1), 1),
            conv(96, SPAN, (2, 3), p=(0, 1)),
            Residual(),
            Residual(),
            Residual(),
        )
        self.locate = nn.Sequential(conv(SPAN, 64, (1, 3), p=(0, 1)), nn.Conv2d(64, 4, 1))
        with torch.no_grad():
            self.locate[-1].bias.copy_(torch.tensor([-2.0, 0.0, 0.0, -1.0]))
        self.project = nn.Sequential(nn.Linear(SPAN, 192), nn.SiLU(), nn.Linear(192, KEY))
        self.log_scale = nn.Parameter(torch.tensor(log(32.0)))
        if not PARAMETERS == sum(p.numel() for p in self.parameters()) <= LIMIT_PARAMS:
            raise ValueError("Camera exceeds budget")

    def forward(self, x):
        if x.ndim != 3 or x.size(1) != 32 or not x.size(2) or x.size(2) % 2:
            raise ValueError("Require complete bands of even width")
        z = self.body(x.unsqueeze(1))
        return self.locate(z).squeeze(2).transpose(1, 2), z.squeeze(2).transpose(1, 2)

    def scale(self):
        return self.log_scale.clamp(log(16.0), log(96.0)).exp()

    def key(self, x):
        return F.normalize(self.project(x).float(), dim=-1)


def group(rows):
    """First address and inverse in order of first occurrence of each visual measurement."""
    a = np.ascontiguousarray(rows)
    if a.ndim != 2 or not a.shape[0] or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("Expected finite measurements for every reference")
    # Treat the two floating representations of zero identically.
    x = np.where(a == 0, 0, a).view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).reshape(-1)
    _, ix, y = np.unique(x, return_index=True, return_inverse=True)
    order = np.argsort(ix)
    names = ix[order]
    ids = np.argsort(order)[y.reshape(-1)]
    assert names[0] == 0 and np.array_equal(a[names][ids], a)
    return names, ids


def unit_keys(eye, projected):
    """One centered unit direction per view. Avoid multiplying the camera norm by its width."""
    if eye.shape != projected.shape or eye.ndim != 2 or len(eye) < 2:
        raise ValueError("Require equally sized views")
    directions = []
    for x in (eye, projected):
        y = x.float() - x.float().mean(0, keepdim=True)
        length = y.norm(dim=-1, keepdim=True)
        if not torch.isfinite(length).all() or (length <= 1.0e-10).any():
            raise ValueError("Degenerate visual direction")
        directions.append(y / length)
    return torch.cat(directions, dim=1) / sqrt(2.0)


@dataclass(frozen=True)
class Space:
    register: tuple
    observations: torch.Tensor
    keys: torch.Tensor
    slots: torch.Tensor
    labels: torch.Tensor

    @classmethod
    @torch.no_grad()
    def build(cls, reader, register=None):
        if register is None:
            register = BookInput("trained").stream(" ").blind().cells + press().cells
        if reader.eye.training or reader.layer.training:
            raise ValueError("Freeze the reference reader")
        raw = optical(reader.eye, register)
        names, ids = group(raw.numpy())
        device = reader.device
        slots = torch.as_tensor(names, device=device, dtype=torch.long)
        labels = torch.as_tensor(ids, device=device, dtype=torch.long)
        obs = raw.to(device)
        rows = obs.index_select(0, slots)
        keys = unit_keys(rows[:, :128], reader.layer.encoder.optical(rows))
        if keys.shape != (len(names), KEY):
            raise ValueError("Wrong optical dimensions")
        return cls(tuple(register), obs, keys, slots, labels)

    def memory(self):
        t = (self.observations, self.keys, self.slots, self.labels)
        return dict(
            positions=len(self.register),
            distinct=len(self.slots),
            bytes=sum(x.numel() * x.element_size() for x in t),
            bitmaps=sum(len(g.rgba) for g in self.register),
        )

    @torch.no_grad()
    def choose(self, network, states):
        """Evaluate the entire normalization, including space. No sampled distractors here."""
        if states.ndim != 2 or states.size(1) != SPAN or not len(states):
            raise ValueError("No detected centers")
        picks = []
        for field in states.split(MAX_VECTORS):
            values = network.key(field) @ self.keys.T
            # Max and partition use an identical set of logits.
            score = values.float() * network.scale()
            largest, ix = score.max(dim=-1)
            mass = (largest - score.logsumexp(-1)).exp()
            picks.append(torch.stack((self.slots[ix].float(), mass), dim=-1))
        out = torch.cat(picks, dim=0).cpu().numpy()
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite camera choice")
        return out


def realize(t, slot, prob):
    """Never discard an unassigned visual mark."""
    gap = t.space > 0.5
    local = 0 if gap else int(slot) if slot > 0 and prob >= MIN_POSTERIOR else None
    return Decision(
        t.index, t.x, t.advance, t.mass, t.space, (), None, float(prob), local, local is None
    )


def pack(bands):
    """Keep padding at the right of the field. Cap the working set even for very wide sheets."""
    begin = 0
    while begin < len(bands):
        n = begin
        width = 0
        while n < len(bands):
            w = max(width, bands[n].picture.width)
            if n > begin and (w * (n - begin + 1) > 32768 or n - begin >= 64):
                break
            width = w
            n += 1
        buf = np.zeros((n - begin, 32, width), dtype=np.uint8)
        for j, b in enumerate(bands[begin:n]):
            buf[j, :, : b.picture.width] = np.asarray(b.picture)
        yield begin, buf
        begin = n


def restore(path, pin, device):
    data = Path(path).read_bytes()
    if not pin or sha256(data).hexdigest() != pin:
        raise ValueError("Verify camera weights")
    state = load(data)
    with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
        net = Camera()
    orig = net.state_dict()
    if state.keys() != orig.keys() or any(
        t.dtype != orig[k].dtype or t.shape != orig[k].shape or not torch.isfinite(t).all()
        for k, t in state.items()
    ):
        raise ValueError("Incomplete or invalid line camera")
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False).to(device=device, memory_format=torch.channels_last)


class FeatureReader:
    """Recover ordered glyphs on one uncut page, retaining original coordinates."""

    def __init__(self, net, space, pin):
        if net.training or any(p.requires_grad for p in net.parameters()):
            raise ValueError("Use a frozen camera")
        self.net = net
        self.space = space
        self.register = space.register
        self.pin = pin
        self.device = space.keys.device
        if next(net.parameters()).device != self.device:
            raise ValueError("Place visual key table with the camera")

    @classmethod
    def load(cls, reader, path, checksum):
        net = restore(path, checksum, reader.device)
        with safe_open(path, framework="np") as file:
            meta = file.metadata() or {}
        if meta.get("context") != reader.fit or meta.get("learning") not in ARMS:
            raise ValueError("Camera belongs to a different reading space")
        result = cls(net, Space.build(reader), checksum)
        result.context = reader.fit
        result.learning = meta["learning"]
        return result

    @torch.inference_mode()
    def read(self, source, *, match=False):
        if match:
            raise ValueError("A second optical search is unavailable")
        im = photo(source)
        pixels = sha256(im.tobytes()).hexdigest()
        ink, bands = measure(im)
        states = []
        all_centers = []
        rects = []
        heads = []
        for start, raw in pack(bands):
            data = torch.as_tensor(raw, device=self.device, dtype=torch.float32) / 255
            score, feature = self.net(data)
            points = score.cpu().numpy()
            rows = []
            columns = []
            for r, mass in enumerate(points):
                line = start + r
                b = bands[line]
                centers = cuts.centers(mass[: b.picture.width // 2])
                if not centers:
                    continue
                if len(centers) + len(rects) > MAX_CELLS:
                    raise ValueError("Too many recovered cells")
                boxes = cuts.boxes(b, centers, ink)
                heads.append((line, len(rects), boxes))
                rects.extend(boxes)
                all_centers.extend(centers)
                rows.extend([r] * len(centers))
                columns.extend(c.index for c in centers)
            if rows:
                states.append(feature[rows, columns])
        if not states:
            raise ValueError("No glyphs detected")
        if sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in rects) > 2 * PIXELS:
            raise ValueError("Excessive measured area")
        outputs = self.space.choose(self.net, torch.cat(states))
        hits = tuple(realize(t, j, v) for t, (j, v) in zip(all_centers, outputs, strict=True))
        cells = tuple(Glyph.from_image(im.crop(box)) for box in rects)
        records = []
        for line, left, boxes in heads:
            for offset in range(0, len(boxes), LIMIT):
                start = left + offset
                stop = left + min(len(boxes), offset + LIMIT)
                records.append(
                    dict(
                        kind="image",
                        original=0,
                        start=start,
                        stop=stop,
                        boxes=boxes[offset : offset + LIMIT],
                        origins=list(range(start, stop)),
                        source=pixels,
                        visual=Folio(cells[start:stop]).fingerprint,
                        line=line,
                        mode="lines",
                        size=im.size,
                        preview=im.size,
                        tilt=0.0,
                        view="centers",
                    )
                )
        real = Tape(Document(cells, tuple(records), (None,) * len(cells)))
        return Reading(real, hits, self.register)
