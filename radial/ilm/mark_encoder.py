"""A small visual metric. The last axis labels coordinates, never characters."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .impressions import mask, SIDE
from .language import Tape
from .quotation import quote

HIDDEN = 80
DIM = 128
TEMPERATURE = 30.0


def conv(cin, cout, *, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False), nn.GroupNorm(4, cout), nn.SiLU()
    )


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.block = nn.Sequential(conv(d, d), nn.Conv2d(d, d, 3, 1, 1, bias=False), nn.GroupNorm(4, d))

    def forward(self, x):
        return F.silu(x + self.block(x))


class Encoder(nn.Module):
    """Encode a full 32 by 32 measurement or its masked two-channel counterpart.

    There is no mixing between batch items. The spatial tensor is an internal
    training target and the normalized vector can index an arbitrary new page.
    """

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv(2, 32, stride=2),
            Residual(32),
            conv(32, 48, stride=2),
            Residual(48),
            conv(48, HIDDEN, stride=2),
            Residual(HIDDEN),
        )
        self.compress = nn.Sequential(
            conv(HIDDEN, 40, kernel=1), nn.Flatten(), nn.Linear(40 * 16, DIM, bias=False)
        )

    def field(self, gray, hole=None):
        if gray.ndim != 3 or tuple(gray.shape[-2:]) != (SIDE, SIDE) or not gray.is_floating_point():
            raise ValueError("Expected a batch of 32 by 32 floating masks")
        if hole is None:
            data = torch.stack((gray, torch.zeros_like(gray)), dim=1)
        else:
            if hole.shape != gray.shape or hole.dtype != torch.bool:
                raise ValueError("One Boolean occlusion map per input is required")
            data = torch.stack((gray.masked_fill(hole, 0), hole.to(gray.dtype)), dim=1)
        return self.stem(data.contiguous(memory_format=torch.channels_last))

    def forward(self, gray):
        return F.normalize(self.compress(self.field(gray)).float(), dim=1, eps=1e-7)


def code_scores(a, b):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or not a.numel() or not b.numel():
        raise ValueError("Expected two nonempty embedding tables of the same width")
    with torch.autocast(device_type=a.device.type, enabled=False):
        return (a.float() @ b.float().T) * TEMPERATURE


def load_encoder(path, digest, *, device="cpu"):
    from safetensors.torch import load

    file = Path(path)
    if not 0 < file.stat().st_size <= 4 * 1024**2:
        raise ValueError("Invalid encoder size")
    buf = file.read_bytes()
    if sha256(buf).hexdigest() != digest:
        raise ValueError("Unexpected glyph encoder")
    state = load(buf)
    if not all(t.dtype == torch.float32 and bool(torch.isfinite(t).all()) for t in state.values()):
        raise ValueError("Expected finite float32 weights")
    model = Encoder()
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def project(encoder, tape, *, batch=256):
    """Return address indices and code vectors. There is no key for a blank."""
    if not isinstance(tape, Tape) or isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        raise ValueError("Use a tape and a positive integer batch size")
    device = next(encoder.parameters()).device
    pieces = []
    ids = []
    raw = []

    def collect():
        data = np.frombuffer(b"".join(raw), np.uint8).reshape(-1, SIDE, SIDE)
        pieces.append(encoder(torch.tensor(data, device=device, dtype=torch.float32) / 255.0))
        raw.clear()

    for j, g in enumerate(tape.cells):
        b = mask(g)
        if b is not None:
            ids.append(j)
            raw.append(b)
            if len(raw) == batch:
                collect()
    if raw:
        collect()
    return tuple(ids), torch.cat(pieces) if pieces else torch.empty((0, DIM), device=device)


@dataclass(frozen=True)
class Match:
    """A forced nearest picture with a score. A score is not a correctness estimate."""

    source: str
    position: int
    cosine: float
    runner_up: float | None

    def reply(self, original):
        if not isinstance(original, Tape) or original.fingerprint != self.source:
            raise ValueError("Different source")
        return quote(original, self.position, self.position + 1)


class Gallery:
    """Question and keys arrive as ordinary visual streams. Return original ink."""

    def __init__(self, encoder, tape):
        self.encoder = encoder
        self.positions, self.codes = project(encoder, tape)
        if not self.positions:
            raise ValueError("Reference contains no open visual marks")
        self.source = tape.fingerprint

    @torch.inference_mode()
    def match(self, query):
        if not isinstance(query, Tape) or len(query) != 1:
            raise ValueError("Supply one pictured mark")
        _, features = project(self.encoder, query)
        if not len(features):
            return None
        vals = (features @ self.codes.T)[0]
        if not bool(torch.isfinite(vals).all()):
            raise ArithmeticError("Nonfinite comparison")
        j = int(vals.argmax())
        top = float(vals[j])
        second = None
        if len(vals) > 1:
            vals[j] = -torch.inf
            second = float(vals.max())
        return Match(self.source, self.positions[j], top, second)
