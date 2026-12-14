"""Read and return original picture bytes, or draw from a distribution on distinct stamps.

The array of images is not a classifier and has no learned coordinates. The output
layer names no character. Distinct encodings of one raster share the same leaf.
"""

from __future__ import annotations

from typing import NamedTuple
from pathlib import Path
import json

import torch
from torch import nn
from torch.nn import functional as F

from .stream_cursive import Cursive, WIDTH
from .stream_selection_base import ROOT, asset

DIRECT = 64
FAN = 256
GROUPS = FAN - DIRECT
RANK = 48
MAXIMUM = DIRECT + GROUPS * FAN
AREA = 256
DOC = Path("evidence/stream-v1/page-encoder/writing/whole-ink/")
LOCAL = Path(".local/stream-v1/page-encoder/writing/whole-ink/")
PLAN = "79e9455890e17d6e7a2612e58464a36a9d9d41bd6f802ef1d65aab919648295a"


def read_pictures(pin, *, root=ROOT, file=None):
    root = Path(root).resolve()
    spec = json.loads(asset(root, DOC / "atlas.json", pin).read_bytes())
    if spec["protocol"] != PLAN or spec["direct"] != DIRECT or not DIRECT < spec["shapes"] <= MAXIMUM:
        raise ValueError("Wrong printed alphabet")
    data = asset(root, LOCAL / "paint.u8" if file is None else file, spec["atlas"]).read_bytes()
    if len(data) != spec["shapes"] * AREA or len(data) != spec["size"]:
        raise ValueError("Incomplete stamp array")
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(-1, AREA)


class Winner(NamedTuple):
    index: torch.Tensor
    logp: torch.Tensor
    visited: torch.Tensor


def addresses(target):
    tail = target >= DIRECT
    group = (target - DIRECT).clamp_min(0).div(FAN, rounding_mode="floor")
    leaf = (target - DIRECT).clamp_min(0) % FAN
    root = torch.where(tail, group + DIRECT, target)
    return root, group, leaf, tail


class Paint(nn.Module):
    """Exact one- or two-stage likelihood. One multiplier per group and latent axis."""

    def __init__(self, length):
        super().__init__()
        if isinstance(length, bool) or not isinstance(length, int) or not DIRECT < length <= MAXIMUM:
            raise ValueError("Require one or more valid groups")
        self.size = length
        self.groups = (length - DIRECT + FAN - 1) // FAN
        self.root = nn.Linear(WIDTH, FAN, bias=False)
        self.project = nn.Linear(WIDTH, RANK, bias=False)
        self.members = nn.Linear(RANK, FAN, bias=False)
        self.gain = nn.Parameter(torch.randn(GROUPS, RANK) * 0.15)
        sizes = torch.ones(FAN, dtype=torch.int64)
        sizes[DIRECT:] = (length - DIRECT - torch.arange(GROUPS) * FAN).clamp(0, FAN)
        self.register_buffer("offset", sizes.float().log(), persistent=False)
        self.register_buffer("sizes", sizes[DIRECT:].float(), persistent=False)
        mask = torch.arange(FAN)[None, :] >= sizes[DIRECT:, None]
        self.register_buffer("blocked", mask, persistent=False)

    def first(self, h):
        return self.root(h).float() + self.offset

    def sub(self, z, j):
        mod = z * (1 + self.gain[j].tanh()).to(z.dtype)
        return self.members(mod).float().masked_fill(self.blocked[j], -torch.inf)

    def study(self, h, targets):
        if targets.dtype != torch.long or h.shape[:-1] != targets.shape:
            raise ValueError("Require long references aligned to decoder states")
        torch._assert_async(((targets >= 0) & (targets < self.size)).all(), "Unknown picture index")
        first, g, k, tail = addresses(targets)
        logits = self.first(h)
        local = self.sub(self.project(h), g)

        def score(a, y):
            return F.cross_entropy(a.reshape(-1, FAN), y.reshape(-1), reduction="none").view_as(y)

        cost = score(logits, first) + tail * score(local, k)
        # This diagnostic is path agreement under teacher forcing, not global image MAP.
        top = logits.argmax(-1) == first
        return cost, top, top & (~tail | (local.argmax(-1) == k))

    def partition(self, h):
        """Reference expansion for testing, including all branches, with gradients."""
        flat = h.reshape(-1, WIDTH)
        t = self.first(flat).log_softmax(-1)
        z = self.project(flat)[:, None]
        g = torch.arange(self.groups, device=h.device)[None]
        local = self.sub(z, g).log_softmax(-1)
        extra = local + t[:, DIRECT : DIRECT + self.groups, None]
        return torch.cat((t[:, :DIRECT], extra.flatten(1)[:, : self.size - DIRECT]), 1).reshape(
            *h.shape[:-1], self.size
        )

    @torch.inference_mode()
    def choose(self, h, *, exhaust=False):
        """Exact image MAP, never a choice of the most probable branch.

        Restrict only by a known singleton's full mass. Ties stay eligible.
        For deployment, reduce all per-member dot products along the same
        contiguous 48 coordinates, including in the exhaustive replay.
        """
        shape = h.shape[:-1]
        if h.shape[-1] != WIDTH or not h.numel() or h.numel() > WIDTH * 8192:
            raise ValueError("Use 1–8192 decoder states")
        if h.dtype not in (torch.float32, torch.float64):
            raise ValueError("Use full precision for selection")
        if torch.is_autocast_enabled(h.device.type):
            raise ValueError("Disable autocast for image selection")
        flat = h.reshape(-1, WIDTH)
        base = self.root(flat).float()
        top = base + self.offset
        singleton, where = top[:, :DIRECT].max(1)
        prior = top[:, DIRECT : DIRECT + self.groups]
        eligible = torch.ones_like(prior, dtype=torch.bool) if exhaust else prior >= singleton[:, None]
        work = eligible.sum(1)
        ii, jj = eligible.nonzero(as_tuple=True)
        index = torch.zeros_like(eligible, dtype=torch.long)
        best = torch.full_like(prior, -torch.inf)
        if ii.numel():
            latent = self.project(flat)
            gains = 1 + self.gain.tanh()
            for i, j in zip(ii.split(256), jj.split(256), strict=True):
                locally = latent[i] * gains[j]
                terms = locally[:, None, :] * self.members.weight[None]
                logits = terms.sum(-1).float().masked_fill(self.blocked[j], -torch.inf)
                peak, leaf = logits.max(1)
                # b/sum(exp(logit-peak)) stays exactly 1 on a uniform branch.
                # Delaying the root normalization avoids leaking log b rounding
                # into the physical tie order of an uninformative query.
                avg = (logits - peak[:, None]).exp().sum(1) / self.sizes[j]
                leaf_score = base[i, DIRECT + j] - avg.log()
                index[i, j] = leaf + FAN * j + DIRECT
                best[i, j] = torch.minimum(leaf_score, prior[i, j])
        branch, slot = best.max(1)
        extra = index.gather(1, slot[:, None])[:, 0]
        # The direct segment precedes every nested group in physical order.
        answer = torch.where(branch > singleton, extra, where)
        probability = torch.maximum(branch, singleton) - top.logsumexp(1)
        torch._assert_async(torch.isfinite(probability).all(), "Nonfinite raster likelihood")
        return Winner(answer.reshape(shape), probability.reshape(shape), work.reshape(shape))


class Writer(Cursive):
    """Same eyes and lifted intervals as the compact pen. The alphabet is fixed data."""

    def __init__(self, images, *, initial=None):
        if images.dtype != torch.uint8 or images.ndim != 2 or images.size(1) != AREA:
            raise ValueError("Use one original byte row per picture")
        if images.device.type != "cpu" or len({bytes(p) for p in images.contiguous().numpy()}) != len(
            images
        ):
            raise ValueError("Require distinct CPU images")
        super().__init__("tied", initial=initial)
        del self.background, self.readout
        self.stroke = nn.Identity()
        self.arm = "whole"
        self.palette = Paint(len(images))
        self.register_buffer("pictures", images.detach().contiguous().clone(), persistent=False)
        if self.sizes()["total"] > 547527:
            raise ArithmeticError("Exceeds the registered generation budget")

    def paint(self, states):
        if self.training:
            raise ValueError("Use the normalized distribution in training")
        selected = self.palette.choose(states)
        return self.pictures[selected.index].float() / 255

    def names(self, ink):
        raise ValueError("Only an external reader may name the final image")

    def forward(self, observations, roles, history, first, targets):
        memory = self.encode(observations, roles)
        h, _ = self.decode(memory, history)
        return (
            self.verbs(memory, h),
            self.starts(memory, h),
            self.stops(memory, h, first),
            self.palette.study(h, targets),
        )
