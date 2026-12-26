"""Predict which rows would change if a different question were asked.

Only the current page is observed. Use no character codes or answer labels.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load as restore
import torch
from torch import nn

HEIGHT = 96
SCALE = 65535


def ink(image):
    if image.mode != "RGB" or not (0 < image.width and 0 < image.height):
        raise ValueError("Expected a nonempty RGB page")
    p = ImageOps.expand(
        image.convert("L"), (0, 0, (-image.width) % 16, (-image.height) % 8), fill=255
    )
    return np.ascontiguousarray(255 - np.asarray(p.reduce(4)))


def select(scores):
    """Exact first maximiser, including the last window and short pages."""
    scores = np.asarray(scores)
    if (
        scores.ndim != 1
        or not 0 < scores.size <= 1 << 25
        or scores.dtype.kind not in "iu"
        or scores.min() < 0
        or scores.max() > SCALE
    ):
        raise ValueError("A page needs one valid integer per scan line")
    mass = np.empty(scores.size + 1, dtype=np.int64)
    mass[0] = 0
    np.cumsum(scores, dtype=np.int64, out=mass[1:])
    n = min(HEIGHT, len(scores))
    sums = mass[n:] - mass[:-n]
    k = int(np.argmax(sums))
    return k, int(sums[k])


@dataclass(frozen=True)
class Focus:
    top: int
    rows: tuple[int, ...]
    mass: int
    rgb: str

    def crop(self, page, *, final=False):
        if (
            page.mode != "RGB"
            or page.height != len(self.rows)
            or sha256(page.tobytes()).hexdigest() != self.rgb
        ):
            raise ValueError("These coordinates belong to another page")
        n = min(len(self.rows), HEIGHT)
        pos = len(self.rows) - n if final else self.top
        piece = page.crop((0, pos, page.width, pos + n))
        result = piece.resize((page.width * 2, n * 2), Image.Resampling.NEAREST)
        if not np.array_equal(np.asarray(result)[::2, ::2], np.asarray(piece)):
            raise ArithmeticError("Cannot recover the original marks")
        return result


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(1, 12, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=(1, 2), padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
        )
        self.vertical = nn.Sequential(
            nn.Conv1d(32, 16, 5, padding=2), nn.SiLU(), nn.Conv1d(16, 1, 1)
        )

    def forward(self, x):
        """B H/4 W/4 unsigned ink to B H/8 log odds."""
        field = self.local(x.float().unsqueeze(1) / 255.0)
        view = torch.cat((field.mean(3), field.amax(3)), 1)
        return self.vertical(view).squeeze(1)

    @classmethod
    def load(cls, path, expected):
        b = Path(path).read_bytes()
        if sha256(b).hexdigest() != expected:
            raise ValueError("Unverified change forecast")
        with torch.random.fork_rng(devices=[]):
            model = cls()
        model.load_state_dict(restore(b), strict=True)
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Invalid coefficient")
        return model.eval().requires_grad_(False)

    @torch.inference_mode()
    def read(self, page):
        if self.training:
            raise ValueError("Freeze the predictor first")
        x = ink(page)
        logits = self(torch.from_numpy(x).unsqueeze(0))[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite forecast")
        peaks = np.rint(torch.sigmoid(logits.double()).cpu().numpy() * SCALE).astype(
            np.int32
        )
        rows = np.repeat(peaks, 8)[: page.height]
        assert len(rows) == page.height
        top, mass = select(rows)
        return Focus(
            top, tuple(rows.tolist()), mass, sha256(page.tobytes()).hexdigest()
        )
