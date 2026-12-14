"""Two-sided mass and relative position of equal, untranscribed strings.

A position contributes an integer pair for every width. The two columns
are zeroth and first moments. No trainable alphabet, candidate answer, or
question by passage outer product is needed.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .stream_attention_transfer import SIDE
from .stream_glance import AREA, STRIDE, Selector
from .stream_image_pointer import CELLS
from .stream_visual_encoder import GLYPH, pick
from .stream_visual_quotation import frame

ARMS = ("copies", "budget")
SEED = 865006
DESIGN = "8bc490998dfe0002695b44a088a4bec3cdb0bb98b13737b30e43fc788d063c32"
WIDTHS = 1, 2, 4, 8, 16
RADII = 1, 8, 32, 128
UNIT = 1 << 19
FEATURES = len(WIDTHS) * (3 + 2 * len(RADII)) * 2


def _classes(keys):
    """Compact integer labels with the zero class reserved for invisible starts."""
    ordered, permutation = keys.sort(dim=1)
    changed = torch.diff(ordered, dim=1, prepend=torch.zeros_like(keys[:, :1])) != 0
    ranks = changed.cumsum(1, dtype=torch.int32)
    return torch.zeros_like(ranks).scatter_(1, permutation, ranks)


def _rounded(x, denominator):
    # Integer numerators may exceed 32 bits before division. Every input
    # count and every rounded output or cumulative sum fits signed int32.
    a = x.long() * UNIT
    return (a.sign() * torch.div(a.abs() + (denominator >> 1), denominator, rounding_mode="trunc")).int()


def _measure(index, offset, question, length, other_length, k, copies):
    b, t = index.shape
    active = index != 0
    q = (active & question).int()
    d = (active & ~question).int()
    z = offset * 2 + k - length
    entries = torch.stack((q, d, q * z, d * z), -1)
    table = entries.new_zeros((b, t + 1, 4))
    at = index.long().unsqueeze(2).expand(-1, -1, 4)
    table.scatter_add_(1, at, entries)
    a, c, x, y = table.gather(1, at).unbind(2)
    source = torch.where(question, c, a)
    moment = torch.where(question, y, x)
    weight = torch.ones_like(source) if copies else torch.where(question, a, c).clamp_min(1)
    # A run absent on the other side has zero of both moments.
    mass = _rounded((source > 0).int(), weight)
    mean = _rounded(moment, source.clamp_min(1) * other_length * weight)
    return torch.stack((mass, mean), -1)


@torch.no_grad()
def deposits(keys, sizes, method):
    """Unscaled integer moments at every start and end, plus field bounds.

    Row lengths are at most 960. Pair identifiers never exceed (960+1)^2,
    and rounded prefix sums never exceed 960*2^19.
    """
    if (
        method not in ARMS
        or keys.ndim != 2
        or not 1 <= len(keys) <= 32
        or not 2 <= keys.shape[1] <= CELLS
    ):
        raise ValueError("Need a compact physical page and an assignment rule")
    b, t = keys.shape
    if (
        sizes.shape != (b, 2)
        or sizes.device != keys.device
        or any(a.dtype not in (torch.int32, torch.int64) for a in (keys, sizes))
    ):
        raise ValueError("Invalid structure or address type")
    torch._assert_async(
        ((sizes > 0) & (sizes <= t)).all() & (sizes.sum(1) <= t).all() & (keys >= 0).all(), "Bad fields"
    )
    i = torch.arange(t, device=keys.device, dtype=torch.int32)[None, :]
    q, d = sizes.int().split(1, 1)
    n = q + d
    question = i < q
    left = torch.where(question, 0, q)
    length = torch.where(question, q, d)
    right = left + length
    opposite = n - length
    classes = _classes(keys.masked_fill(i >= n, 0))
    starts = []
    ends = []
    for k in WIDTHS:
        if k > t:
            v = classes.new_zeros((b, t, 2))
        else:
            if k != 1:
                step = k // 2
                nxt = F.pad(classes[:, step:], (0, step))
                match = (classes != 0) & (nxt != 0) & (i + k <= right)
                classes = _classes((classes * (t + 1) + nxt).masked_fill(~match, 0))
            v = _measure(classes, i - left, question, length, opposite, k, method == "copies")
        starts.append(v)
        ends.append(v if k == 1 or k > t else F.pad(v[:, : t - k + 1], (0, 0, k - 1, 0)))
    return torch.cat(starts, -1), torch.cat(ends, -1), left, right


def _prefix(x):
    return F.pad(x.cumsum(1, dtype=torch.int32), (0, 0, 1, 0))


def _sample(x, columns):
    return x.gather(1, columns.long().unsqueeze(-1).expand(-1, -1, x.shape[-1]))


@torch.no_grad()
def features(keys, sizes, method):
    starts, ends, left, right = deposits(keys, sizes, method)
    # At a padded position all samples use the last cut of its field.
    a = _prefix(starts)
    b = _prefix(ends)
    pos = torch.arange(keys.shape[1], device=keys.device, dtype=torch.int32)[None, :]
    here = torch.minimum(pos, right)
    after = torch.minimum(pos + 1, right)
    before = _sample(b, here)
    following = _sample(a, after)
    start = _sample(a, left)
    end = _sample(a, right)
    values = [end - start, before - start, end - following]
    for r in RADII:
        values.append(before - _sample(b, torch.maximum(here - r, left)))
        values.append(_sample(a, torch.minimum(after + r, right)) - following)
    # Before division each raw sum is exact. The first 20 coordinates
    # contain the total mass and the rest summarize the two surroundings.
    u = torch.cat(values, -1).reshape(*keys.shape, -1, 2).float()
    normal = u / (u[..., :1] + UNIT)
    return normal.flatten(2).masked_fill((pos >= right).unsqueeze(-1), 0)


class Deposits(nn.Module):
    def __init__(self, method):
        super().__init__()
        if method not in ARMS:
            raise ValueError("Unknown weighting")
        self.method = method
        self.entry = nn.Linear(FEATURES, 32, bias=False)
        self.exit = nn.Linear(FEATURES, 64, bias=False)
        nn.init.zeros_(self.entry.weight)
        nn.init.zeros_(self.exit.weight)


class Landmarks(Selector):
    def __init__(self, method):
        super().__init__("shift")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            self.extension = Deposits(method)
        if self.dimensions()["total"] != 392226:
            raise ValueError("Unexpected model size")

    def states(self, page, bank):
        keys, layout, attention, sizes = page
        b, t = keys.shape
        if (
            attention is not None
            or layout.shape != (b, t, SIDE)
            or bank.ndim != 2
            or bank.size(1) != AREA
        ):
            raise ValueError("Need physical observations in the original coordinate system")
        evidence = features(keys, sizes, self.extension.method)
        torch._assert_async((keys < len(bank)).all(), "Unknown image address")
        src, role, live, dst, valid = frame(sizes, t, STRIDE)
        pictures = bank[keys].float().masked_fill((keys == 0)[..., None], 0)
        locations = layout.float() / 255
        # The two projections have no bias. Mask all structural sites as in
        # Selector.states, retaining its exact computation at initialization.
        margins = pick(locations, src).masked_fill((role != GLYPH)[..., None], 0)
        projected = pick(self.extension.entry(evidence), src).masked_fill((role != GLYPH)[..., None], 0)
        early = self.early(margins) + projected
        sequence = self.field(pick(pictures, src), role, early, live)
        output = pick(sequence, dst) + self.late(locations) + self.extension.exit(evidence)
        return output.masked_fill(~valid[..., None], 0)
