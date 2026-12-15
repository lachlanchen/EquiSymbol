"""Change the internal origin of four-cell groups without moving a source address."""

import numpy as np
import torch
from torch.nn import functional as F

from .stream_glance import Field, Selector, STRIDE, AREA, GLYPH, PAD, CELLS

SEED = 8123307
ORDER = (0, 2, 1, 3)


def phases(n):
    """Shuffle each short cycle independently of optimizer/dropout randomness."""
    if n < 1:
        raise ValueError("Need a positive number of updates")
    rng = np.random.Generator(np.random.PCG64(SEED))
    return [int(k) for _ in range((n + 3) // 4) for k in rng.permutation(4)][:n]


def offsets(origin):
    if not isinstance(origin, int) or isinstance(origin, bool) or not 0 <= origin < 4:
        raise ValueError("Unknown origin")
    return (origin, (origin + 2) % 4, origin)


def pack(x, live, s):
    b, t, c = x.shape
    if s not in range(STRIDE) or t % STRIDE or live.shape != (b, t):
        raise ValueError("Invalid shifted group")
    if s:
        x = F.pad(x, (0, 0, s, STRIDE - s))
        live = F.pad(live, (s, STRIDE - s), value=False)
    return x.reshape(b, -1, STRIDE * c), live.reshape(b, -1, STRIDE).any(-1)


def restore(x, s, t):
    b, w, c = x.shape
    if s not in range(STRIDE) or t % STRIDE or c % STRIDE or w * STRIDE != t + STRIDE * bool(s):
        raise ValueError("Incomplete group return")
    return x.reshape(b, -1, c // STRIDE)[:, s : s + t]


class LaneField(Field):
    """Identical trained tensors to Field, with an external grouping phase."""

    origin = 0

    def forward(self, pictures, roles, extra=None, live=None):
        shifts = offsets(self.origin)
        if (
            pictures.ndim != 3
            or roles.shape != pictures.shape[:2]
            or roles.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Need one role per glyph or turn")
        b, t, d = pictures.shape
        if not 0 < t <= CELLS + STRIDE or t % STRIDE or d != AREA:
            raise ValueError("Bad field width")
        if live is None:
            live = roles != PAD
        if live.shape != roles.shape or live.dtype != torch.bool:
            raise ValueError("Invalid mask")
        torch._assert_async(live.any(-1).all(), "No live cells")
        seen = self.eye(pictures)
        first = torch.where((roles == GLYPH)[..., None], seen, self.special(roles).to(seen.dtype))
        if extra is not None:
            if extra.shape != first.shape:
                raise ValueError("Invalid side channels")
            first = first + extra.to(first.dtype)
        omitted = ~live[..., None]
        cells = first = first.masked_fill(omitted, 0)
        for i, s in enumerate(shifts):
            x, m = pack(cells, live, s)
            x = x + self.phase[i].to(x.dtype)
            for layer in self.blocks:
                x = layer(x, self.cs[:, :, : x.size(1)], m[:, None, None, :])
            cells = restore(x, s, t).masked_fill(omitted, 0)
        aligned, _ = pack(cells, live, shifts[-1])
        summary = restore(self.split(self.norm(aligned)), shifts[-1], t)
        bordered = F.pad(first, (0, 0, 1, 1))
        neighborhood = bordered.unfold(1, 3, 1).transpose(2, 3).reshape(b, t, -1)
        return self.output(summary + self.detail(neighborhood)).masked_fill(omitted, 0)


def reader():
    """The single-pass deployment can instead load these weights into Selector('shift')."""
    return Selector("shift", LaneField("shift"))


def combine(logits):
    """Legal scores for each phase. All addresses already refer to original ink."""
    if logits.ndim != 2 or len(logits) != 4 or logits.shape[1] < 1 or not np.isfinite(logits).all():
        raise ValueError("Expected four finite rows of legal scores")
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max(1, keepdims=True)
    logs = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
    probs = np.exp(logs)
    avg_log = np.logaddexp.reduce(np.sort(logs, axis=0), axis=0) - np.log(4.0)
    first = probs[list(ORDER[:3])].sum(0)
    top = int(first.argmax())
    other = first.copy()
    other[top] = -np.inf
    gap = float(first[top] - other.max(initial=0.0))
    # Require a conservative guard over 1 for roundoff; no claim of exact real logit evaluation.
    certificate = gap > 1.0 + 1e-10
    choice = int(avg_log.argmax())
    if certificate and choice != top:
        raise ArithmeticError("Three-phase certificate did not survive")
    js = float(np.sum(probs * (logs - avg_log)) / (4 * np.log(2.0)))
    phase_choices = logits.argmax(1).tolist()
    return dict(
        choices=phase_choices,
        distinct=len(set(phase_choices)),
        pooled=choice,
        three=top,
        margin=gap,
        certified=bool(certificate),
        js_bits=max(js, 0.0),
    ), avg_log
