"""A compact visual writer that reads and writes with one optical basis.

The geometric atom is an actual 16 by 16 array. A printed name is a
post-commit interpretation. The causal input never receives its digits.
"""

from __future__ import annotations
from dataclasses import replace
import torch
from torch import nn
from torch.nn import functional as F

from . import stream_visible_reply as old
from .stream_scalar import RADIX
from .stream_glance import Field, pack, ungroup

WIDTH = 96
PHASES = 4
BUDGET = 547527
ARMS = ("tied", "separate")
SEED = 8123053


class Sheet(Field):
    """Same eye and 0/2/0 boundary shifts as the shorter page model."""

    def __init__(self):
        super().__init__("shift")
        self.cs = old.angles(replace(self.shape.configuration, groups=1025))

    def forward(self, pictures, roles, extra, live):
        if pictures.ndim != 3 or roles.shape != pictures.shape[:2] or live.shape != roles.shape:
            raise ValueError("Misaligned visual roles")
        b, t, k = pictures.shape
        if not (1 <= t <= 4096 and t % 4 == 0 and k == 256 and extra.shape == (b, t, 32)):
            raise ValueError("Use 4-aligned 16-pixel cells")
        torch._assert_async(live.any(-1).all(), "Cannot read an empty source")
        eyes = self.eye(pictures)
        local = torch.where((roles == old.GLYPH)[..., None], eyes, self.special(roles).to(eyes.dtype))
        start = (local + extra.to(local.dtype)).masked_fill(~live[..., None], 0)
        cells = start
        for step, delta in enumerate(self.shape.shifts):
            x, mask = pack(cells, live, delta)
            x = x + self.phase[step].to(x.dtype)
            for layer in self.blocks:
                x = layer(x, self.cs[:, :, : x.size(1)], mask[:, None, None, :])
            cells = ungroup(x, delta, t).masked_fill(~live[..., None], 0)
        grouped = self.norm(cells.reshape(b, t // 4, -1))
        whole = self.split(grouped).reshape(b, t, -1)
        local = F.pad(start, (0, 0, 1, 1)).unfold(1, 3, 1).transpose(2, 3).reshape(b, t, -1)
        return self.output(whole + self.detail(local)).masked_fill(~live[..., None], 0)


class Cursive(old.Writer):
    """The ordinary writer's event alphabet, legal-copy masks and sampler.

    Storing a single repeated layer leaves four *different* KV cache entries.
    Only the optical tensors, primary fields and optional readout are stored.
    """

    def __init__(self, arm="tied", *, initial=None):
        nn.Module.__init__(self)
        if arm not in ARMS:
            raise ValueError("Expected tied or separate optical synthesis")
        self.arm = arm
        self.page = Sheet()
        if initial is not None:
            self.page.load_state_dict(initial, strict=True)
        page = replace(self.page.shape.configuration, groups=1025)
        cfg = old.Configuration(page=page, width=WIDTH, depth=PHASES, heads=4, hidden=112, pointer=32)
        self.cfg = cfg
        c = page.channels
        d = cfg.width
        r = page.restore
        h = cfg.pointer
        self.marker = nn.Embedding(17, c, padding_idx=old.CELL)
        self.format = nn.Embedding(17, c, padding_idx=old.CELL)
        with torch.no_grad():
            self.marker.weight.normal_(0, 0.12)
            self.format.weight.normal_(0, 0.03)
            self.marker.weight[old.CELL].zero_()
            self.format.weight[old.CELL].zero_()
        self.kv = nn.Linear(r, 2 * d, bias=False)
        self.slots = nn.Linear(r, 2 * h, bias=False)
        self.register_buffer("angle", old.angles(cfg), persistent=False)
        self.event = nn.Embedding(6, d, padding_idx=old.VOID)
        self.count = nn.Linear(1, d, bias=False)
        self.report = nn.LayerNorm(d)
        self.phase = nn.Parameter(torch.randn(PHASES, d) * 0.04)
        self.turn = old.Layer(cfg, True)
        self.norm = nn.LayerNorm(d)
        self.stroke = nn.Sequential(nn.Linear(d, d, bias=False), nn.LayerNorm(d))
        self.background = nn.Parameter(torch.full((old.AREA,), -1.8))
        self.choose = nn.Linear(d, 5)
        self.start = nn.Linear(d, h, bias=False)
        self.end = nn.Sequential(nn.Linear(d + r, h), nn.GELU(), nn.Linear(h, h))
        self.length = nn.Linear(d, cfg.distance + 1)
        self.readout = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, sum(RADIX)))
        # Starting from a copy rather than an independent random draw is essential.
        if arm == "separate":
            self.inverse = nn.Parameter(self.page.eye[0].weight.detach().clone())

    def sizes(self):
        counts = {}
        for name, x in self.named_parameters():
            key = name.split(".")[0]
            counts[key] = counts.get(key, 0) + x.numel()
        counts["total"] = sum(counts.values())
        return counts

    def encode(self, observations, roles):
        if (
            roles.ndim != 2
            or observations.shape[:2] != roles.shape
            or observations.ndim != 3
            or observations.size(-1) not in (256, 384)
            or roles.dtype not in (torch.int64, torch.int32)
        ):
            raise ValueError("Use original ink planes and structural roles")
        # Old measurement archives have 128 additional channels. Discard them
        # before invoking any learned operation, even during training.
        ink = observations[..., -256:]
        use = roles == old.CELL
        valid = roles != old.SOURCE_PAD
        shadow = torch.arange(roles.size(1), device=roles.device)[None].masked_fill(use, 0)
        field = roles.gather(1, torch.cummax(shadow, dim=1).values)
        tags = torch.where(use, old.GLYPH, torch.where(valid, old.TURN, old.PAD))
        extra = self.marker(roles) + self.format(field)
        src = self.page(ink, tags, extra, valid)
        key, val = self.kv(src).view(*roles.shape, 2, self.cfg.heads, -1).unbind(2)
        start, end = self.slots(src).chunk(2, -1)
        return old.Memory(
            src, valid, use, old.chains(roles), key.transpose(1, 2), val.transpose(1, 2), start, end
        )

    def feedback(self, history):
        picture = self.report(self.page.eye(history.ink.float()).flatten(-2))
        size = self.count(history.width.float().clamp_min(1).log2().unsqueeze(-1) / 4)
        return torch.where(
            (history.event == old.INK)[..., None],
            picture + size,
            self.event(history.event).to(picture.dtype),
        )

    def decode(self, memory, history, *, past=None, cache=False):
        offset = 0
        if past is not None:
            if (
                not cache
                or len(past) != PHASES
                or history.width.size(1) != 1
                or any(x.shape != past[0][0].shape for kv in past for x in kv)
            ):
                raise ValueError("Use all depth caches and one new visible action")
            offset = past[0][0].size(2)
        t = offset + history.width.size(1)
        if not offset < t <= self.cfg.groups:
            raise ValueError("Reply exceeds this context")
        cs = self.angle[:, :, offset:t]
        x = self.feedback(history)
        saved = []
        for k in range(PHASES):
            x = x + self.phase[k].to(x.dtype)
            x, pair = self.turn(x, cs, memory, None if past is None else past[k], cache=cache)
            if cache:
                saved.append(pair)
        return self.norm(x), tuple(saved)

    def paint(self, stroke):
        basis = self.page.eye[0].weight if self.arm == "tied" else self.inverse
        signals = F.linear(stroke, basis.T, self.background)
        unit = signals.float().sigmoid()
        raster = (unit * 255).round() / 255
        return raster.detach() + (unit - unit.detach())

    def names(self, ink):
        """A separate reading of bytes. It is never used to choose the next mark."""
        if ink.shape[-1] != 256:
            raise ValueError("Read only actual stamps")
        x = self.page.eye[1](self.page.eye[0](ink))
        return self.readout(x)

    def forward(self, observations, roles, history, first, reference=None):
        packet = super().forward(observations, roles, history, first)
        if reference is None:
            return packet
        # The extra reading losses cannot drive the painter via its output.
        predicted = packet[1].detach()
        clean, visible = self.names(torch.cat((reference, predicted), 1)).chunk(2, 1)
        return (*packet, clean, visible)
