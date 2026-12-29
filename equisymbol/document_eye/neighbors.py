"""Read the other marks on a page before committing to a transcription.

The original camera alternatives and source pixels always remain available.
The predictor has no vocabulary-sized output matrix or per-direction parameters.
"""

from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from . import observe

D = 160
K = observe.K
GAPS = (1, 2, 4, 8, 16, 32)
RADIUS = 1 + sum(GAPS)
FLOOR = 1e-12


def shift(x, k):
    """Copy row i-k to i. Unlike roll this does not wrap."""
    if not k:
        return x
    m = min(abs(k), x.size(1))
    if k > 0:
        return F.pad(x[:, :-m], (0, 0, m, 0))
    return F.pad(x[:, m:], (0, 0, 0, m))


class Layer(nn.Module):
    def __init__(self, offset, width):
        super().__init__()
        self.offset = offset
        self.norm = nn.LayerNorm(width)
        self.here = nn.Linear(width, 2 * width)
        self.there = nn.Linear(width, 2 * width, bias=False)

    def forward(self, x, live):
        h = self.norm(x) * live
        state = self.here(h) + self.there(shift(h, self.offset))
        return (x + F.glu(state)) * live


class Flank(nn.Module):
    def __init__(self, sign, width):
        super().__init__()
        self.sign = sign
        self.layers = nn.ModuleList(Layer(sign * k, width) for k in GAPS)

    def forward(self, x, live):
        for f in self.layers:
            x = f(x, live)
        return shift(x, self.sign)


def gather(table, index):
    """Negative indices are unspecified directions. Never alias direction zero."""
    n, d = table.shape
    values = torch.index_select(table, 0, index.clamp_min(0).flatten())
    return values.view(*index.shape, d) * (index >= 0)[..., None]


class Context(nn.Module):
    """Strict prediction from the other measured rows, in both directions."""

    def __init__(self, source=768, width=D):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(source), nn.Linear(source, width, bias=False)
        )
        self.measure = nn.Linear(6 + K, width)
        self.left = Flank(1, width)
        self.right = Flank(-1, width)
        self.joint = nn.Sequential(
            nn.LayerNorm(2 * width),
            nn.Linear(2 * width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
        self.scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.width = width

    def bank(self, directions):
        return F.normalize(self.project(directions.detach()).float(), dim=-1, eps=1e-7)

    def predict(self, page, live, table):
        col = page[..., :K].long()
        proposals = gather(table, col)
        # Keep relative geometry to adjacent rows out of both towers.
        facts = page[..., K : 2 * K + 6]
        mixture = (proposals * facts[..., :K, None]).sum(-2)
        x = (math.sqrt(self.width) * mixture + self.measure(facts)) * live[..., None]
        flanks = torch.cat([f(x, live[..., None]) for f in (self.left, self.right)], -1)
        unit = F.normalize(self.joint(flanks).float(), dim=-1, eps=1e-7)
        return unit * self.scale.clamp(0.0, math.log(80.0)).exp(), proposals

    def forward(self, page, live, directions):
        table = self.bank(directions)
        proposal, choices = self.predict(page, live, table)
        logits = (choices * proposal[..., None, :]).sum(-1)
        return logits, proposal, table


def combine(weights, scores, indices):
    """Condition on the proposed list. Keep unknown and one-choice input exact."""
    prior = weights.clamp_min(FLOOR).log()
    values = (scores.float() + prior).masked_fill(indices < 0, -torch.inf)
    valid = (indices >= 0).any(-1, keepdim=True)
    return torch.where(valid, values, prior)


@dataclass(frozen=True)
class Reading:
    corrected: np.ndarray
    scores: np.ndarray
    shifted_scores: np.ndarray | None = None

    @property
    def labels(self):
        return winners(self.corrected)


def winners(page):
    w = page[:, K : 2 * K].argmax(-1)
    return page[np.arange(len(page)), w].astype(np.int32)


def reweight(marks, scores):
    """The best camera alternative wins a tie. Never sort or rewrite proposals."""
    if scores.shape != (len(marks), K) or not np.isfinite(scores).all():
        raise ValueError("Missing or invalid context scores")
    idx = marks[:, :K]
    old = marks[:, K : 2 * K]
    if np.any(old < 0) or not np.allclose(old.sum(-1), 1, atol=2e-5):
        raise ValueError("The camera did not supply a normalized list")
    real = idx >= 0
    # Evaluate in double precision even on an inference GPU. Round just once.
    weights = np.log(np.maximum(FLOOR, old.astype(np.float64))) + scores
    logits = np.where(real, weights, -np.inf)
    mask = real.sum(-1) > 1
    out = marks.copy()
    z = logits[mask]
    p = np.exp(z - z.max(-1, keepdims=True))
    out[mask, K : 2 * K] = p / p.sum(-1, keepdims=True)
    return out


@torch.inference_mode()
def read(model, directions, marks, *, control=False):
    """One page. The optional displacement is used only for a mismatch control."""
    if (
        marks.ndim != 2
        or marks.shape[1] != observe.CHANNELS
        or len(marks) > observe.LIMIT
        or not np.isfinite(marks).all()
    ):
        raise ValueError("Invalid camera rows")
    labels = marks[:, :K]
    if (
        np.any(labels < -1)
        or np.any(labels >= len(directions))
        or not np.equal(labels, labels.astype(np.int32)).all()
    ):
        raise ValueError("Invalid camera directions")
    if not len(marks):
        empty = np.empty((0, K), np.float32)
        return Reading(marks.copy(), empty, empty if control else None)
    device = directions.device
    x = torch.tensor(marks, device=device, dtype=torch.float32).unsqueeze(0)
    live = torch.ones(x.shape[:2], device=device, dtype=torch.bool)
    bank = model.bank(directions)
    pred, choices = model.predict(x, live, bank)

    def evaluate(y):
        return (y[:, :, None, :] * choices).sum(-1)[0].cpu().numpy()

    scores = evaluate(pred)
    other = evaluate(pred.roll(len(marks) // 2, dims=1)) if control else None
    return Reading(reweight(marks, scores), scores, other)
