"""A page-to-region pointer and paired visual word encoders, independent of any lexicon."""

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F

H, W = 1024, 640
STEP = 4
BINS = H // STEP
WORDS = (32, 160)
NLETTERS = 18
A = 27
WIDTH = 128
TEMP = 0.06
TYPES = ("free", "balanced")
READOUT = ("both", "shape", "letters")


def directions(width=WIDTH):
    if width <= A or width & (width - 1):
        raise ValueError("Expected a power of two above the alphabet size")
    return torch.tensor(
        [[1 - 2 * ((i & j).bit_count() % 2) for j in range(width)] for i in range(1, A + 1)],
        dtype=torch.float32,
    ) / math.sqrt(width)


def conv(a, b, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv2d(a, b, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


def line(a, b, kernel, dilation=1):
    return nn.Sequential(
        nn.Conv1d(a, b, kernel, 1, (kernel // 2) * dilation, dilation, bias=False),
        nn.BatchNorm1d(b),
        nn.SiLU(),
    )


class Residual(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.net = nn.Sequential(line(c, c, 3, d), nn.Conv1d(c, c, 1, bias=False), nn.BatchNorm1d(c))

    def forward(self, x):
        return F.silu(x + self.net(x))


class Locator(nn.Module):
    """One peak per first line with decoded, normalized left and right edges."""

    def __init__(self):
        super().__init__()
        self.view = nn.Sequential(
            conv(1, 16, 2, 5),
            conv(16, 24, 2),
            conv(24, 32, (1, 2)),
            conv(32, 40, (1, 2)),
            conv(40, 48, (1, 2)),
            conv(48, 24),
        )
        self.sequence = nn.Sequential(
            line(24 * 20, 128, 1),
            Residual(128, 1),
            Residual(128, 2),
            Residual(128, 4),
            Residual(128, 8),
            Residual(128, 16),
            Residual(128, 1),
        )
        self.output = nn.Conv1d(128, 9, 1)
        self.register_buffer(
            "centers", torch.tensor([0.09, -0.0075, 0.19, 0.022, 0.26, -0.0075, 0.865, 0.055])
        )
        self.register_buffer("units", torch.tensor([0.04, 0.008, 0.055, 0.02, 0.04, 0.008, 0.18, 0.06]))
        self.register_buffer("ys", (torch.arange(BINS).float() + 0.5) / BINS)
        self.register_buffer("vertical", torch.tensor([0, 1] * 4).float())

    def forward(self, x):
        z = self.view(x).transpose(2, 3).flatten(1, 2)
        z = self.output(self.sequence(z)).transpose(1, 2).float()
        edges = self.centers + z[:, :, 1:] * self.units + self.ys[:, None] * self.vertical
        return z[:, :, 0], edges


@dataclass(frozen=True)
class Proposal:
    score: float
    word: tuple
    answer: tuple


def proposals(logits, edges, maximum=24):
    if logits.ndim != 1 or edges.shape != (len(logits), 8):
        raise ValueError("Expected one page")
    confidence = logits.sigmoid()
    peaks = F.max_pool1d(confidence[None, None], 7, stride=1, padding=3)[0, 0]
    keep = torch.where((confidence == peaks) & (confidence >= 0.03))[0]
    output = []
    for i in keep[torch.argsort(confidence[keep], descending=True, stable=True)].tolist():
        box = edges[i].clamp(0, 1).tolist()
        x, y, r, b, x2, y2, r2, b2 = box
        if (
            not all(map(math.isfinite, box))
            or r - x < 0.018
            or b - y < 0.004
            or r2 - x2 < 0.1
            or b2 - y2 < 0.004
            or x >= x2
        ):
            continue
        if any(abs(p.word[1] - y) < 0.014 for p in output):
            continue
        output.append(Proposal(float(confidence[i]), tuple(box[:4]), tuple(box[4:])))
        if len(output) >= maximum:
            break
    return output


class WordReader(nn.Module):
    """Predict a visual descriptor and up to eighteen ordered letter distributions."""

    def __init__(self, kind):
        super().__init__()
        if kind not in TYPES:
            raise ValueError("Unknown letter projection")
        self.kind = kind
        self.trunk = nn.Sequential(
            conv(1, 24),
            conv(24, 32, 2),
            conv(32, 48),
            conv(48, 64, 2),
            conv(64, 80),
            conv(80, 96, (2, 1)),
            conv(96, 96, (2, 1)),
            conv(96, 96, (2, 1)),
        )
        self.sequence = nn.Sequential(
            line(96, 128, 3), Residual(128, 1), Residual(128, 2), Residual(128, 4), Residual(128, 1)
        )
        self.pool = nn.Sequential(
            nn.Conv1d(128, 32, 1), nn.Flatten(), nn.Linear(32 * 40, 256), nn.BatchNorm1d(256)
        )
        self.keys = nn.Parameter(torch.randn(NLETTERS, 128) * 0.02)
        self.scale = nn.Parameter(torch.randn(40, 128) * 0.02)
        self.attend = nn.MultiheadAttention(128, 4, batch_first=True)
        self.norm = nn.LayerNorm(128)
        self.out = nn.Sequential(nn.Linear(128, 192), nn.SiLU(), nn.Linear(192, WIDTH))
        self.register_buffer("bank", directions(), persistent=False)
        if kind == "free":
            self.letters = nn.Parameter(self.bank.clone())

    def forward(self, word):
        v = self.sequence(self.trunk(word).squeeze(2))
        embed = F.normalize(self.pool(v).float(), dim=1)
        query = self.keys[None].expand(v.size(0), -1, -1)
        keys = v.transpose(1, 2) + self.scale[None]
        y = self.attend(query, keys, keys, need_weights=False)[0]
        weights = self.bank if self.kind == "balanced" else self.letters
        logits = F.linear(self.out(self.norm(y)), weights).float()
        return embed, logits


def pair_scores(x, y):
    """Bhattacharyya overlap weighted by probability of visible content."""
    z, a = x
    t, b = y
    shape = z.float() @ t.float().T
    p = a.float().softmax(-1)
    q = b.float().softmax(-1)
    px = p[:, :, 1:].clamp_min(1e-30).sqrt().flatten(1)
    qx = q[:, :, 1:].clamp_min(1e-30).sqrt().flatten(1)
    length = (1 - p[:, :, 0]).sum(1)[:, None] + (1 - q[:, :, 0]).sum(1)[None, :]
    letters = (px @ qx.T) * 2 / length.clamp_min(0.001)
    return dict(shape=shape, letters=letters, both=0.55 * shape + 0.45 * letters)


def pixel_scores(x, y):
    return F.normalize(x.float().flatten(1), dim=1) @ F.normalize(y.float().flatten(1), dim=1).T


def parameters(model):
    return sum(z.numel() for z in model.parameters())
