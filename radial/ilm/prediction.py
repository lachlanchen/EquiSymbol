"""Predict local changes in hidden representations while preserving the original glyph carrier.

Blocks and targets operate in batch-local *physical positions*. The target and the
predictor are training-only. Nothing here decodes text or looks up a character.
"""

from __future__ import annotations

from copy import deepcopy
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

from ..stream_glance import STRIDE
from ..stream_visual_encoder import pick, GLYPH, MASK
from ..stream_visual_quotation import frame, blank_question
from ..stream_attention_transfer import SIDE

MODES = ("effect", "whole", "same", "displaced", "detached")
DECAY = 0.996
FLOOR = 1.0e-6
BLOCK = 8
COEFFICIENT = 2.0


class Views(NamedTuple):
    """Student, label-free targets, and positions on the original page."""

    prediction: torch.Tensor
    target: torch.Tensor
    control: torch.Tensor
    mask: torch.Tensor


def blocks(sizes, width, paired, *, generator=None, block=BLOCK):
    """Mask random source blocks without consulting the ink, matching marks or answers."""
    if (
        sizes.ndim != 2
        or sizes.shape[1] != 2
        or sizes.dtype not in (torch.int32, torch.int64)
        or block < 1
        or width < 2
        or not len(sizes)
    ):
        raise ValueError("Need question and page lengths")
    torch._assert_async(((sizes > 0).all() & (sizes.sum(1) <= width).all()), "Impossible page geometry")
    if paired:
        if len(sizes) % 2:
            raise ValueError("Unpaired pages")
        torch._assert_async((sizes[::2] == sizes[1::2]).all(), "Paired views must share addresses")
        sizes = sizes[::2]
    device = sizes.device
    slots = (width + block - 1) // block
    q, n = sizes.long().split(1, dim=1)
    count = (n + block - 1) // block
    # The fallback must be independent of the labels used to decide inclusion.
    mask = (torch.randint(4, (len(q), slots), device=device, generator=generator) == 0) & (
        torch.arange(slots, device=device)[None] < count
    )
    single = (
        torch.rand((len(q), 1), dtype=torch.float64, device=device, generator=generator) * count
    ).long()
    mask = mask | ((~mask.any(1, keepdim=True)) & (torch.arange(slots, device=device)[None] == single))
    pos = torch.arange(width, device=device)[None] - q
    hidden = mask.gather(1, pos.clamp_min(0) // block) & (pos >= 0) & (pos < n)
    return hidden.repeat_interleave(2, 0) if paired else hidden


def masked_states(reader, page, bank, hidden):
    """Same group geometry as the ordinary reader. Strip repeat features before both projections."""
    ids, layout, attention, sizes = page
    if (
        hidden.dtype != torch.bool
        or hidden.shape != ids.shape
        or layout.shape != (*ids.shape, SIDE)
        or attention is not None
        or ids.dtype not in (torch.int32, torch.int64)
        or bank.ndim != 2
        or bank.shape[-1] != 256
    ):
        raise ValueError("Expected a mask on anonymous visual input")
    width = ids.shape[1]
    src, roles, live, dst, valid = frame(sizes, width, STRIDE)
    question = torch.arange(width, device=ids.device)[None] < sizes[:, 0:1]
    torch._assert_async((~hidden | (~question & valid)).all(), "Mask must cover only the source")
    # Cut *before* measuring. No hidden pixel reaches the encoder, even through residual paths.
    keys = ids.masked_fill(hidden | ~valid, 0)
    ink = bank[keys].float().masked_fill((keys == 0)[..., None], 0)
    loc = F.pad(layout[..., :8].float() / 255, (0, SIDE - 8))
    margins = pick(loc, src).masked_fill((roles != GLYPH)[..., None], 0)
    roles = roles.masked_fill(hidden.gather(1, src) & (roles == GLYPH), MASK)
    vec = reader.field(pick(ink, src), roles, reader.early(margins), live)
    return (pick(vec, dst) + reader.late(loc)).masked_fill(~valid[..., None], 0)


def displace(x, sizes):
    """Permute a passage by half its length. Padded and question positions are left in place."""
    pos = torch.arange(x.shape[1], device=x.device)[None]
    q, n = sizes.long().split(1, dim=1)
    shift = q + (pos - q + n // 2) % n
    index = torch.where((pos >= q) & (pos < q + n), shift, pos)
    return pick(x, index)


def targets(intact, empty, sizes, paired, mode):
    """Form the difference in float32 before matching another printing."""
    if mode not in MODES or intact.shape != empty.shape or sizes.shape != (intact.shape[0], 2):
        raise ValueError("Incompatible target order or shape")
    effect = intact.float() - empty.float()
    vec = intact.float() if mode == "whole" else effect
    if paired and mode != "same":
        if len(sizes) % 2:
            raise ValueError("Unpaired targets")
        torch._assert_async((sizes[0::2] == sizes[1::2]).all(), "View misalignment")
        vec = vec.index_select(0, torch.arange(len(vec), device=vec.device) ^ 1)
    other = displace(vec, sizes)
    if mode == "displaced":
        return other, vec
    return vec, other


def cosine(p, t):
    return F.cosine_similarity(p.float(), t.float(), dim=-1, eps=FLOOR)


def losses(views):
    """Match occupied mask sites only. Every hidden picture gets one vote."""
    pred, wanted, control, hidden = views
    if (
        hidden.dtype != torch.bool
        or hidden.shape != pred.shape[:2]
        or pred.shape != wanted.shape
        or pred.shape != control.shape
    ):
        raise ValueError("Unaligned states")
    count = hidden.sum()
    torch._assert_async((hidden.any(1)).all(), "Each page needs a target")
    real = cosine(pred, wanted)
    other = cosine(pred.detach(), control)
    loss = (1 - real).masked_fill(~hidden, 0).sum() / count
    with torch.no_grad():
        num = (wanted.float().square().sum(-1) < FLOOR**2) & hidden
        metrics = torch.stack(
            (
                count.double(),
                (real * hidden).sum().double(),
                (other * hidden).sum().double(),
                num.sum().double(),
            )
        )
    return loss, metrics


class Predictor(nn.Module):
    """Shared backbone with disposable prediction and moving target paths."""

    def __init__(self, reader):
        super().__init__()
        self.reader = reader
        channels = reader.field.shape.output
        self.head = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, 2 * channels),
            nn.GELU(),
            nn.Linear(2 * channels, channels),
        )
        self.target = deepcopy(reader).requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.target.eval()
        return self

    @torch.no_grad()
    def advance(self, decay=DECAY):
        if not 0 <= decay < 1:
            raise ValueError("EMA decay outside [0,1)")
        torch._foreach_lerp_(list(self.target.parameters()), list(self.reader.parameters()), 1 - decay)

    def forward(self, page, bank, hidden, paired, mode):
        if self.target.training:
            raise ValueError("Target must be in evaluation mode")
        with torch.no_grad():
            clean = self.target.states(page, bank)
            blind = self.target.states(blank_question(page), bank)
            target, control = targets(clean, blind, page.sizes, paired, mode)
        ctx = masked_states(self.reader, page, bank, hidden)
        if mode == "detached":
            # Traverse the same backward graph, but keep the training signal out of the reader.
            ctx = ctx.detach() + ctx * 0.0
        return Views(self.head(ctx), target, control, hidden)
