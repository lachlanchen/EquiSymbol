"""Read an arbitrary ordered set of isolated print crops with one shared line model."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2
import torch

from .glyph_pixels import ink_field
from .stream_column import single_logmass


def conditional(p):
    """CTC normalized over the mutually exclusive one-symbol histories.

    Divide every path by the product of blank probabilities. For each
    letter, a legal path has just one nonempty run. The mass for runs
    ending at a frame equals its odds times (1 + previous mass).
    The log-domain version covers degenerate inputs and large odds.
    """
    if p.ndim < 2 or p.shape[-1] < 2 or not p.numel():
        raise ValueError("Expected frames with CTC blank followed by symbols")
    p = p.double()
    b = p[..., 0]
    v = p[..., 1:]
    if not (torch.isfinite(p).all() and (v.amax(-1) - b).clamp_min(0).sum(-1).max() < 650):
        ret = single_logmass(p).softmax(-1)
    else:
        odds = (v - b.unsqueeze(-1)).exp()
        run = odds[..., 0, :]
        total = run
        for j in range(1, p.shape[-2]):
            run = (1 + run) * odds[..., j, :]
            total = total + run
        norm = total.sum(-1, keepdims=True)
        ret = total / norm if norm.min() > 1e-260 else single_logmass(p).softmax(-1)
    if not torch.isfinite(ret).all():
        raise ValueError("No one-symbol event has positive mass")
    return ret


def letter_plane(image, stretch=1.0, square=False):
    tile = np.zeros((32, 44), np.float32)
    if min(image.size) < 2:
        return tile
    fg = ink_field(image)
    x, y, w, h = cv2.boundingRect((fg > 0.38).astype("u1"))
    if not w * h:
        return tile
    h0 = 24
    w0 = max(2, min(36, round(h0 * stretch * (1.0 if square else w / h))))
    i, j = (32 - h0) // 2, (44 - w0) // 2
    tile[i : i + h0, j : j + w0] = cv2.resize(
        fg[y : y + h, x : x + w], (w0, h0), interpolation=cv2.INTER_AREA if h > h0 else cv2.INTER_LINEAR
    )
    return tile


@dataclass(frozen=True)
class Reading:
    symbol: str
    probability: float


class LetterReader:
    """The alphabet belongs to the pretrained visual transducer, never to a table of captions."""

    def __init__(self, camera):
        self.net = camera.reader.line
        self.alphabet = camera.reader.alphabet
        self.device = next(self.net.parameters()).device

    @torch.inference_mode()
    def distribution(self, images, styles):
        if not 1 <= len(styles) <= 12 or not 1 <= len(images) <= 128:
            raise ValueError("Batch must have characters and views")
        pending = [letter_plane(pic, stretch, square) for stretch, square in styles for pic in images]
        prob = []
        for start in range(0, len(pending), 12):
            raster = torch.from_numpy(np.stack(pending[start : start + 12])).unsqueeze(1).to(self.device)
            lp = self.net.dense(self.net.optical_features(raster))
            prob.append(conditional(lp).cpu())
        q = torch.cat(prob)
        if q.shape[1] != len(self.alphabet):
            raise ValueError("Invalid optical alphabet")
        return q.view(len(styles), len(images), -1).numpy()

    def tops(self, dist):
        codes = dist.argmax(axis=-1)
        return tuple(
            Reading(self.alphabet[int(k)], float(q[k])) for q, k in zip(dist, codes, strict=True)
        )

    def __call__(self, cells, styles=((1.0, False),)):
        result = []
        imgs = []
        for c in cells:
            imgs.append(c.original())
            if len(imgs) == 32:
                result.extend(self.tops(self.distribution(imgs, styles).mean(0)))
                imgs.clear()
        if imgs:
            result.extend(self.tops(self.distribution(imgs, styles).mean(0)))
        return tuple(result)


@dataclass(frozen=True)
class UncertainLetter:
    """The posterior is conditioned on exactly one read character."""

    code: int
    low: float
    high: float
    groups: int


def intervals(odds):
    """Sum the products of all contiguous nonempty runs along the frame axis."""
    if odds.ndim != 3 or odds.shape[1] == 0:
        raise ValueError("Expected nonempty B x T x K")
    total = run = odds[:, 0, :]
    for t in range(1, odds.shape[1]):
        run = (1 + run) * odds[:, t, :]
        total = total + run
    return total


def _exact(gate, groups, query, weight):
    # Compute in log space on extraordinary logits. Do not return a made-up
    # score if the one-symbol conditioning event has zero mass.
    flat = weight.flatten(0, 1)
    v = (query @ flat.T).view(*groups.shape, weight.shape[1])
    lp = (groups.log_softmax(-1).unsqueeze(-1) + v.log_softmax(-1)).flatten(-2)
    lp = torch.cat((torch.zeros_like(gate[..., None]), lp - gate[..., None]), -1)
    return conditional(lp)


@torch.inference_mode()
def letter_bounds(features, weights, tolerance=0.005, first=4):
    """Branch and bound for CTC with a two-level softmax.

    The sum of a group's unnormalized masses is bounded above by the
    single-run recurrence on its group odds. Each interval's within-group
    factors sum to at most one, even with a different conditional softmax
    at every frame. Unexpanded bounds are *not* individual probabilities.
    """
    gate, groups, query = (p.double() for p in features)
    if (
        gate.ndim != 2
        or not gate.numel()
        or groups.ndim != 3
        or query.ndim != 3
        or weights.ndim != 3
        or gate.shape != groups.shape[:2]
        or gate.shape != query.shape[:2]
        or groups.shape[-1] != weights.shape[0]
        or query.shape[-1] != weights.shape[-1]
        or not 0 <= tolerance < 1
        or not isinstance(first, int)
        or isinstance(first, bool)
        or first <= 0
    ):
        raise ValueError("Not a grouped line transducer")
    group_count, n, rank = weights.shape
    batch, t = gate.shape
    if min(group_count, n, rank) < 1:
        raise ValueError("Missing class rows")
    logodds = groups.log_softmax(-1) - gate.unsqueeze(-1)
    result = [None] * batch
    limit = logodds.amax(-1).clamp_min(0).sum(1)
    risky = (limit >= 630) | ~torch.isfinite(limit) | (t > 512)

    def fallback(mask):
        for r in mask.nonzero().flatten().tolist():
            probs = _exact(gate[r : r + 1], groups[r : r + 1], query[r : r + 1], weights.double())[0]
            j = int(probs.argmax())
            result[r] = UncertainLetter(j, float(probs[j]), float(probs[j]), group_count)

    if risky.any():
        fallback(risky)
    active = (~risky).nonzero().flatten()
    if not len(active):
        return tuple(result)
    g = logodds[active].exp()
    priorities, order = intervals(g).sort(dim=1, descending=True, stable=True)
    # Roundoff slack at comparisons in ordinary double precision. Mathematical
    # statements concern real arithmetic. Always benchmark numerical parity.
    rev = priorities.flip(1).cumsum(1).flip(1) * 1.000001
    z = gate.new_zeros(len(active))
    peak = z.clone()
    winners = torch.full((len(active),), group_count * n, dtype=torch.long, device=gate.device)
    first = min(first, group_count)
    start = 0
    while len(active):
        stop = min(group_count, max(first, start * 2))
        picked = order[:, start:stop]
        k = stop - start
        mat = weights[picked].flatten(1, 2).double()
        local = query[active].bmm(mat.transpose(1, 2)).reshape(len(active), t, k, n).softmax(-1)
        odds = g.gather(2, picked.unsqueeze(1).expand(-1, t, -1))
        values = intervals((odds.unsqueeze(-1) * local).flatten(-2)).view(-1, k, n)
        z = z + values.sum((1, 2))
        one, slot = values.max(-1)
        high = one.amax(1)
        code = (picked * n + slot).masked_fill(one != high[:, None], group_count * n).amin(1)
        winners = torch.where((high > peak) | ((high == peak) & (code < winners)), code, winners)
        peak = torch.maximum(high, peak)
        rest = rev[:, stop] if stop < group_count else torch.zeros_like(z)
        rival = priorities[:, stop] * 1.000001 if stop < group_count else torch.zeros_like(z)
        lo = peak / (z + rest)
        hi = peak / z
        ok = (z > 1e-250) & (peak > rival) & (hi - lo <= tolerance)
        # Require a separated best code up to the final expansion. Exact
        # in-group ties choose the lowest alphabet index.
        if stop == group_count:
            for r in active[~ok].tolist():
                mask = torch.arange(batch, device=gate.device) == r
                fallback(mask)
        for r, j, p, q in zip(
            active[ok].tolist(), winners[ok].tolist(), lo[ok].tolist(), hi[ok].tolist(), strict=True
        ):
            result[r] = UncertainLetter(j, p, q, stop)
        if stop == group_count:
            break
        keep = ~ok
        active, order, g, priorities, rev, z, peak, winners = (
            a[keep] for a in (active, order, g, priorities, rev, z, peak, winners)
        )
        start = stop
    return tuple(result)


@torch.inference_mode()
def bounded(eye, cells, stretch=1.0, tolerance=0.005):
    """Read variable-size source glyphs. Unknowns retain their original pixels."""
    results = []
    cells = list(cells)
    for start in range(0, len(cells), 12):
        imgs = [letter_plane(c.original(), stretch) for c in cells[start : start + 12]]
        x = torch.from_numpy(np.stack(imgs)).unsqueeze(1).to(eye.device)
        result = letter_bounds(eye.net.optical_features(x), eye.net.weight, tolerance)
        results.extend((eye.alphabet[r.code], r) for r in result)
    return tuple(results)
