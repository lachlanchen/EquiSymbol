"""A visual reader with shared analysis and synthesis of short groups of ink.

The network never receives a character identity. A cell shares its evidence
between at most three adjacent sites. After global attention the same map
carries context back to each original address. The local residual is kept
at full resolution. A separate tied output draws a 16 by 16 image first.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

from safetensors.torch import load
import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_attention_transfer import SIDE
from radial.stream_glance_reader import Reader as PictureReader
from radial.stream_image_pointer import CELLS, INTERVAL, Page, joint
from radial.stream_scalar import RADIX, Reading, modes
from radial.stream_folio import Folio, Glyph
from radial.stream_thumbnail import Thumbnail
from radial.stream_visual_encoder import (
    GLYPH,
    MASK,
    PAD,
    AREA,
    Block,
    Configuration,
    angles,
    pick,
)

LOCAL = 96
GLOBAL = 128
STRIDE = 4
PASSES = 8
ARMS = ("blocked", "aligned", "offset", "fixed")
HOME = 1 / 32


class Plan(NamedTuple):
    weights: torch.Tensor  # [batch, sites, 4, 3], relative site choices -1, 0, +1
    mass: torch.Tensor  # [batch, sites, 1]
    live: torch.Tensor  # [batch, sites]
    question: torch.Tensor  # [batch, sites]
    shift: torch.Tensor | None  # left padding per row, absent on continuous text
    size: int  # original width with right padding


def place(x, groups, shift):
    """Protect the question to passage boundary. No interior symbol added."""
    if shift is None:
        return x.unflatten(1, (groups, STRIDE))
    col = torch.arange(groups * STRIDE, device=x.device)
    at = (col - shift).clamp(0, x.shape[1] - 1)
    return pick(x, at).unflatten(1, (groups, STRIDE))


def return_to_page(x, plan):
    x = x.flatten(1, 2)
    if plan.shift is None:
        return x
    col = torch.arange(plan.size, device=x.device)
    return pick(x, col + plan.shift)


def merge(values):
    """Accumulate three deposits into each site without global scattering."""
    preceding, current, following = values.unbind(2)
    return current + F.pad(preceding[:, 1:], (0, 0, 0, 1)) + F.pad(following[:, :-1], (0, 0, 1, 0))


def deposits(x, weights, shift):
    grouped = place(x, weights.shape[1], shift)
    return merge(weights.transpose(-1, -2) @ grouped)


def pool(x, plan):
    """D⁻¹ Wᵀ x. Only the occupied sites have positive mass."""
    weighted = deposits(x, plan.weights.to(x.dtype), plan.shift)
    return weighted / plan.mass.clamp_min(HOME).to(weighted.dtype)


def spread(x, plan):
    """W x. Padding is discarded and each live row sums to one."""
    neighbours = torch.stack((F.pad(x[:, :-1], (0, 0, 1, 0)), x, F.pad(x[:, 1:], (0, 0, 0, 1))), dim=2)
    return return_to_page(plan.weights.to(x.dtype) @ neighbours, plan)


class Grouping(nn.Module):
    def __init__(self):
        super().__init__()
        self.choice = nn.Linear(LOCAL, 3, bias=False)
        nn.init.zeros_(self.choice.weight)
        self.register_buffer(
            "bias",
            torch.tensor([[-0.5, 0.0, -4.0], [-2.0, 0.0, -3.0], [-3.0, 0.0, -2.0], [-4.0, 0.0, -0.5]]),
            persistent=False,
        )

    def forward(self, x, live, first, fixed):
        b, t, _ = x.shape
        if first is None:
            if t % STRIDE:
                raise ValueError("Pad the reading to a complete group")
            shift = None
            groups = t // STRIDE
            mask = live.reshape(b, groups, STRIDE)
            question = torch.zeros((b, groups), dtype=torch.bool, device=x.device)
        else:
            # A single prefix pad rather than two padded streams. The question
            # ends exactly on the boundary. The passage always starts at phase 0.
            shift = (-first[:, None].long()) % STRIDE
            groups = (t + 2 * STRIDE - 2) // STRIDE
            j = torch.arange(groups * STRIDE, device=x.device) - shift
            mask = (j.ge(0) & j.lt(t) & live.gather(1, j.clamp(0, t - 1))).view(b, groups, STRIDE)
            question = (mask & (j.view(b, groups, STRIDE) < first[:, None, None])).any(-1)
        occupied = mask.any(-1)
        adjacent = occupied[:, 1:] & occupied[:, :-1] & (question[:, 1:] == question[:, :-1])
        allowed = torch.stack(
            (F.pad(adjacent, (1, 0)), torch.ones_like(occupied), F.pad(adjacent, (0, 1))), -1
        )
        raw = self.choice(x)
        if fixed:
            raw = raw * 0
        with torch.autocast(x.device.type, enabled=False):
            delta = place(raw.float(), groups, shift)
            logits = (delta + self.bias).masked_fill(~allowed[:, :, None], -torch.inf)
            shares = (1 - HOME) * logits.softmax(-1) + logits.new_tensor([0.0, HOME, 0.0])
            weights = shares * mask.unsqueeze(-1)
            mass = merge(weights.sum(2).unsqueeze(-1))
        return Plan(weights, mass, occupied, question, shift, t)


class Stencil(nn.Module):
    """A gated visual stencil with explicitly separated input fields."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(LOCAL)
        self.inwards = nn.Linear(LOCAL, 2 * LOCAL, bias=False)
        self.outwards = nn.Linear(LOCAL, LOCAL, bias=False)

    def forward(self, x, live, first, stride):
        n = min(x.size(1), stride)
        same = live[:, n:] & live[:, :-n] & (first[:, n:] == first[:, :-n])
        gate, v = self.inwards(self.norm(x)).chunk(2, -1)
        left, centre, right = v.chunk(3, -1)
        y = torch.cat(
            (
                F.pad(left[:, :-n] * same[..., None], (0, 0, n, 0)),
                centre,
                F.pad(right[:, n:] * same[..., None], (0, 0, 0, n)),
            ),
            -1,
        )
        return x + self.outwards(F.silu(gate) * y)


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.eye = nn.Sequential(
            nn.Linear(AREA, LOCAL), nn.GELU(), nn.Linear(LOCAL, 32), nn.LayerNorm(32)
        )
        self.enter = nn.Linear(32, LOCAL)
        self.special = nn.Embedding(4, LOCAL, padding_idx=GLYPH)
        self.phase = nn.Parameter(torch.zeros(STRIDE, LOCAL))
        nn.init.normal_(self.phase, std=0.07)
        self.edges = Stencil()
        self.local = nn.LayerNorm(LOCAL)
        self.grouping = Grouping()
        self.compress = nn.Linear(LOCAL, GLOBAL)
        self.iteration = nn.Parameter(torch.randn(PASSES, GLOBAL) * 0.02)
        cfg = Configuration(
            channels=GLOBAL,
            stride=1,
            restore=GLOBAL,
            hidden=128,
            heads=4,
            depth=PASSES,
            groups=(CELLS + 2 * STRIDE - 2) // STRIDE,
        )
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(2)])
        self.register_buffer("rotations", angles(cfg), persistent=False)
        self.norm = nn.LayerNorm(GLOBAL)
        self.expand = nn.Linear(GLOBAL, LOCAL)
        self.gate = nn.Linear(LOCAL, LOCAL)
        self.refine = Stencil()
        self.finish = nn.LayerNorm(LOCAL)
        self.drop = nn.Dropout(0.07)

    def forward(self, pixels, roles, fixed, first=None, features=None):
        b, t, _ = pixels.shape
        if not 1 <= t <= CELLS or pixels.size(2) != AREA or roles.shape != (b, t):
            raise ValueError("Need one 16 by 16 grayscale field per position")
        live = roles != PAD
        const = first is None
        col = torch.arange(t, device=roles.device)[None, :]
        if const:
            is_question = torch.zeros_like(live)
            offset = col
        else:
            is_question = col < first[:, None]
            offset = col - first[:, None]
        sight = self.enter(self.eye(pixels))
        x = torch.where((roles == GLYPH)[..., None], sight, self.special(roles).to(sight.dtype))
        x = x + self.phase[offset % STRIDE].to(x.dtype)
        for n in (1, 2, 1):
            x = self.edges(x, live, is_question, n)
        h = self.local(x)
        plan = self.grouping(h, live, first, fixed)
        # Repetition channels can compare both streams. Inject them only after
        # deciding the shares from the local ink in each field independently.
        if features is not None:
            h = h + features.to(h.dtype)
        y = self.compress(pool(h, plan))
        rho = self.rotations[:, :, : y.size(1)]
        for j in range(PASSES):
            focus = not const and j in (0, 4)
            keep = plan.question if focus else plan.live
            y = self.blocks[j % 2](y + self.iteration[j].to(y.dtype), rho, keep[:, None, None, :])
        z = self.norm(y)
        context = spread(self.expand(z), plan)
        x = h + self.drop(context) * (2 * torch.sigmoid(self.gate(h)))
        for n in (2, 1):
            x = self.refine(x, live, is_question, n)
        return self.finish(x), z, plan


class PooledReader(nn.Module):
    """One set of parameters for inpainting and visual question answering."""

    def __init__(self, fixed=False):
        super().__init__()
        self.fixed = fixed
        self.field = Field()
        self.layout = nn.Linear(SIDE, LOCAL)
        self.ends = nn.Linear(LOCAL, 2 + 64)
        self.length = nn.Parameter(-torch.arange(1, INTERVAL + 1).float().log())
        self.pen = nn.Linear(LOCAL, LOCAL)
        self.background = nn.Parameter(torch.full((AREA,), -2.4))
        self.interpret = nn.Linear(32, sum(RADIX))
        nn.init.zeros_(self.interpret.bias)

    def size(self):
        return sum(p.numel() for p in self.parameters())

    def name(self, ink):
        """An optional reading of the image. There is no other path to these logits."""
        return self.interpret(self.field.eye(ink))

    def draw(self, states):
        """The visible bytes are also the ones that the interpreter reads."""
        h = self.pen(states)
        image = F.linear(h, self.field.eye[0].weight.T, self.background).float().sigmoid()
        quantized = (image * 255).round() / 255
        return image + (quantized - image).detach() if self.training else quantized

    def restore(self, pixels, roles, positions):
        h, _, _ = self.field(pixels, roles, self.fixed)
        ink = self.draw(pick(h, positions))
        return ink, self.name(ink)

    def fields(self, page: Page, bank):
        ix, layout, attention, sizes = page
        b, t = ix.shape
        if (
            attention is not None
            or not 2 <= t <= CELLS
            or not 1 <= b <= 32
            or sizes.shape != (b, 2)
            or layout.shape != (b, t, SIDE)
            or bank.ndim != 2
            or bank.size(1) != AREA
            or ix.dtype not in (torch.int32, torch.int64)
            or sizes.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Require picture addresses, geometry and two lengths")
        torch._assert_async(((ix >= 0) & (ix < len(bank))).all(), "Invalid picture index")
        torch._assert_async(((sizes > 0).all() & (sizes.sum(1) <= t).all()), "Invalid field size")
        live = torch.arange(t, device=ix.device)[None] < sizes.sum(1, keepdim=True)
        role = torch.where(live, torch.where(ix == 0, MASK, GLYPH), PAD)
        pixels = bank[ix].float().masked_fill((ix == 0)[..., None], 0.0)
        late = self.layout(layout.float() / 255)
        h, z, plan = self.field(pixels, role, self.fixed, sizes[:, 0], late)
        ends, left, right = self.ends(self.field.drop(h) + late).split((2, 32, 32), -1)
        scores = joint(ends[..., 0], ends[..., 1], left, right, self.length, sizes[:, 0], sizes.sum(1))
        return scores, z, plan

    def forward(self, page, bank):
        return self.fields(page, bank)[0]


class Reader(PictureReader):
    """The readout uses the original page images regardless of their spelling."""

    def __init__(self, net, arm, checksum, compiled=None):
        if (
            not isinstance(net, PooledReader)
            or net.training
            or arm not in ARMS
            or net.fixed != (arm == "fixed")
            or any(p.requires_grad for p in net.parameters())
        ):
            raise ValueError("Require the matching frozen reader")
        self.layer = net
        self.device = next(net.parameters()).device
        self.arm = arm
        self.fit = checksum
        self.sensor = Thumbnail(compiled=compiled)

    @torch.inference_mode()
    def complete(self, folio, hidden):
        """Replace selected marks in parallel. Return only those drawings, in caller order.

        An optional scalar hypothesis is read from each quantized picture.
        The model uses no observation from a hidden site and no token or
        external dictionary at any site.
        """
        if not isinstance(folio, Folio) or not 1 <= len(folio) <= CELLS:
            raise ValueError("A nonempty visual stream is required")
        positions = tuple(hidden)
        if (
            not positions
            or any(
                not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(folio)
                for i in positions
            )
            or len(set(positions)) != len(positions)
        ):
            raise ValueError("Need distinct hidden positions in the stream")
        omit = set(positions)
        n = ((len(folio) + STRIDE - 1) // STRIDE) * STRIDE
        x = torch.zeros(1, n, AREA)
        roles = torch.full((1, n), PAD, dtype=torch.long)
        roles[:, : len(folio)] = GLYPH
        roles[:, list(positions)] = MASK
        visible = [i for i in range(len(folio)) if i not in omit]
        if visible:
            thumb = self.sensor([folio.cells[i] for i in visible])
            x[0, visible] = torch.from_numpy(thumb.copy()).float().div_(255).half().float()
        ink, scores = self.layer.restore(
            x.to(self.device), roles.to(self.device), torch.tensor([positions], device=self.device)
        )
        pixels = (255 - (255 * ink).round()).to(torch.uint8)[0].cpu().numpy()
        rgba = pixels[..., None].repeat(4, axis=2)
        rgba[..., 3] = 255
        folio = Folio(tuple(Glyph(16, 16, g.tobytes(), method="pooled") for g in rgba))
        ds, logs = modes(scores[0])
        return Reading(folio, tuple(tuple(row) for row in ds.tolist()), tuple(logs.tolist()))

    @classmethod
    def load(cls, checkpoint, *, arm, checksum, device="cpu", compiled=None):
        blob = Path(checkpoint).read_bytes()
        if not checksum or sha256(blob).hexdigest() != checksum:
            raise ValueError("Unexpected visual reader weights")
        net = PooledReader(fixed=arm == "fixed")
        net.load_state_dict(load(blob), strict=True)
        if net.fixed and net.field.grouping.choice.weight.count_nonzero():
            raise ValueError("Adaptive weights cannot be released as a fixed reader")
        return cls(net.to(device).eval().requires_grad_(False), arm, checksum, compiled)
