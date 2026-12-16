"""Choose two documents in a collection without naming any of their marks."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load
from torch import nn

from . import evidence_runs as runs

PARAMETERS = 13025
ROUTES = ("linked", "individual", "coverage")


class PairIndex(nn.Module):
    """Logits of an unordered pair under the same learned map in both directions."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(runs.WIDTH, 40), nn.GELU(), nn.Linear(40, 24), nn.GELU())
        self.compare = nn.Sequential(
            nn.Linear(2 * 24 + runs.WIDTH, 48), nn.GELU(), nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1)
        )
        if sum(p.numel() for p in self.parameters()) != PARAMETERS:
            raise ValueError("Check index width")

    def forward(self, scores, individual=False):
        """Give a symmetric matrix before masking diagonal or padding.

        One row per article, one leading column of individual measurements,
        one column per potential partner. The controller retains every node
        value and the same architecture, but sees zero on all directed edges.
        """
        b, n, w, c = scores.shape
        if not 2 <= n <= runs.LIMIT or w != n + 1 or c != runs.WIDTH:
            raise ValueError("Check visual features")
        single = self.encoder(scores[:, :, 0])
        dest = single[:, None, :, :].expand(-1, n, -1, -1)
        links = scores[:, :, 1:]
        if individual:
            links = torch.zeros_like(links)
        z = self.compare(torch.cat((dest.transpose(1, 2), dest, links), -1)).float().squeeze(-1)
        return (z + z.transpose(-1, -2)) * 0.5


def masked(logits, counts):
    """Return entries for i<j only. Padding cannot win a tie."""
    b, n, k = logits.shape
    if n != k or counts.shape != (b,):
        raise ValueError("Check active document counts")
    r = torch.arange(n, device=logits.device)
    allowed = (r[:, None] < r[None, :]) & (r[None, :] < counts[:, None, None])
    return logits.masked_fill(~allowed, -torch.inf).flatten(1)


def coverage(x):
    """Independent coverage ranking with equal weight for each run length."""
    individual = x[:, :, 0].unflatten(-1, (-1, 12))
    z = (individual[..., 2] + individual[..., 4]).sum(-1) * 0.5
    return z[:, None, :] + z[:, :, None]


@dataclass(frozen=True)
class Selection:
    indices: tuple[int, int]
    probability: float | None
    margins: tuple[tuple[int, int, float], ...]


class Selector:
    """A compact visual routing layer. There is no learned location embedding."""

    def __init__(self, net=None, mode="coverage"):
        if mode not in ROUTES or ((mode == "coverage") != (net is None)):
            raise ValueError("Supply the specified source model")
        if net is not None and (not isinstance(net, PairIndex) or net.training):
            raise ValueError("Restore the index in evaluation mode")
        self.net = net
        self.mode = mode

    @classmethod
    def load(cls, path, *, checksum, mode="linked", device="cpu"):
        raw = Path(path).read_bytes()
        if not checksum or sha256(raw).hexdigest() != checksum:
            raise ValueError("Unexpected source index")
        net = PairIndex()
        net.load_state_dict(load(raw), strict=True)
        return cls(net.eval().requires_grad_(False).to(device), mode)

    @torch.inference_mode()
    def choose(self, features):
        a = np.asarray(features)
        if a.ndim != 3 or a.shape[1:] != (len(a) + 1, runs.WIDTH) or not 2 <= len(a) <= runs.LIMIT:
            raise ValueError("Supply a single bundle of article features")
        if not np.all(np.isfinite(a)) or np.any(a < 0) or np.any(a > 1.0001):
            raise ValueError("Expected visual cover fractions")
        x = torch.as_tensor(a, dtype=torch.float32).unsqueeze(0)
        if self.mode == "coverage":
            z = coverage(x)
        else:
            x = x.to(next(self.net.parameters()).device)
            z = self.net(x, individual=self.mode == "individual").cpu()
        if not torch.isfinite(z).all():
            raise ArithmeticError("Invalid scores")
        flat = masked(z, torch.tensor([len(a)]))[0].double()
        idx = int(flat.argmax())
        i, j = divmod(idx, len(a))
        p = None if self.mode == "coverage" else float(flat.softmax(0)[idx])
        margins = tuple(
            (k, m, float(flat[idx] - z[0, k, m])) for k in range(len(a)) for m in range(k + 1, len(a))
        )
        return Selection((i, j), p, margins)

    def images(self, q, pages):
        return self.choose(runs.images(q, pages))

    def labels(self, q, pages, white=()):
        return self.choose(runs.rows(q, pages, white))
