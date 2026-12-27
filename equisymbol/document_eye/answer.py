"""Visible page bank, executable reading order and neural answer decisions."""

from dataclasses import dataclass
from hashlib import sha256
from struct import pack
import numpy as np
from PIL import Image
import torch
from equisymbol.ink_span import interval
from . import reader as m


@dataclass
class Tape:
    """Concatenated variable-width colour marks, with no character labels."""

    area: np.ndarray
    rgb: np.ndarray

    def __post_init__(self):
        if (
            self.area.ndim != 2
            or self.area.shape[1] != 4
            or self.area.dtype.kind not in "iu"
        ):
            raise ValueError("Bad address geometry")
        lo = self.area[:, :2].astype(np.int64)
        wh = self.area[:, 2:].astype(np.int64) - lo
        if not np.all((wh >= 1) & (wh <= 256)) or np.any(lo < 0):
            raise ValueError("Invalid crop")
        if self.rgb.ndim != 1 or self.rgb.dtype != np.uint8:
            raise ValueError("Expected packed RGB")
        offsets = np.cumsum(np.prod(wh, axis=1) * 3)
        self.cuts = np.concatenate(([0], offsets))
        self.wh = wh
        if len(self.rgb) != self.cuts[-1]:
            raise ValueError("Short crop sequence")

    @classmethod
    def page(cls, picture, view):
        if picture.size != view.size:
            raise ValueError("Geometry and image disagree")
        rgb = np.asarray(picture if picture.mode == "RGB" else picture.convert("RGB"))
        frames = view.frames.astype("<i4")
        raw = b"".join(rgb[y:b, x:a].tobytes() for x, y, a, b in frames.tolist())
        return cls(frames, np.frombuffer(raw, np.uint8))

    def __len__(self):
        return len(self.area)

    def payload(self, i):
        if not 0 <= i < len(self):
            raise IndexError("Missing visual mark")
        return self.rgb[self.cuts[i] : self.cuts[i + 1]].tobytes()

    def at(self, i):
        raw = self.payload(i)
        return Image.frombytes("RGB", tuple(self.wh[i]), raw)

    def stream(self, locations):
        return [self.at(i) for i in locations]

    def fingerprint(self, locations):
        h = sha256()
        h.update(pack("<I", len(locations)))
        for i in locations:
            h.update(pack("<II", *self.wh[i]))
            h.update(self.payload(i))
        return h.hexdigest()

    def transcribe(self, camera):
        """Names can be attached only after this readback of the delivered cells."""
        ids = []
        for i in range(0, len(self), 512):
            cells = self.stream(range(i, min(len(self), i + 512)))
            ids.extend(camera.cells(cells)[:, 0].astype(int).tolist())
        return np.asarray(ids, "<i4")


@torch.inference_mode()
def readout(model, marks, ask):
    if not len(marks) or not len(ask):
        return np.zeros((0, 1 + m.ov.DIM), np.float32)
    device = model.prior.directions.device
    data = m.batch([marks], [ask], device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, shape, _ = model(data)
    return (
        torch.cat([logits.sigmoid()[:, :, None], shape], -1)[0, : len(marks)]
        .cpu()
        .numpy()
    )


def select(post, full):
    if len(post):
        return m.decisions(post[:, 0], post[:, 1:], full)
    names = ["grid", "continuous", "mean", "threshold"] if full else ["grid"]
    return {name: np.zeros(0, dtype=np.int64) for name in names}


@torch.inference_mode()
def quotation(prior, marks, ask):
    """Return the complete evidence for Transfer's sliding endpoint prediction."""
    if not len(marks) or not len(ask):
        return np.empty((0, 3), np.float32)
    device = prior.directions.device

    def project(rows):
        return m.mixture(prior, torch.as_tensor(rows[None], device=device))[0]

    pieces = []
    page, q = project(marks), project(ask)
    marker = prior.marker
    first = len(q) + 2
    for j, k in interval.windows(len(page), len(q)):
        xs = torch.cat((marker[1:2], q, marker[2:3], page[j:k], marker[2:3]))
        segment = torch.arange(len(xs), device=device) >= first
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            logits = prior.reader(xs[None], segment.long()[None])[1][
                0, first:-1
            ].float()
        pieces.append(torch.cat([logits.new_full((k - j, 1), j), logits], dim=1))
    return torch.cat(pieces).cpu().numpy()


def quoted(sites):
    if not len(sites):
        return np.zeros(0, dtype=np.int64)
    rows = []
    for group in np.split(sites, np.flatnonzero(np.diff(sites[:, 0])) + 1):
        rows.append((int(group[0, 0]), group[:, 1], group[:, 2]))
    x, y, _ = interval.choose(rows)
    return np.arange(x, y)
