"""Point to original cells using the same visual context as the missing-glyph task."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file
import torch
from torch import nn

from .stream_attention_transfer import SIDE
from .stream_image_pointer import CELLS, INTERVAL, Page, joint
from .stream_selection_base import ROOT, asset
from .stream_unlabelled_reader import Reader, camera, CAMERA_SHA
from .stream_visual_encoder import Context, Configuration, GLYPH, TURN, PAD, Block, angles, pick

ARMS = ("pages", "random", "fast")
CARD = Path("evidence/stream-v1/page-encoder/questions")
INTERACTION = 64
DEPTH = 2


def frame(sizes, width, step):
    """Two complete fields with turn boundaries and an inverse map to page positions."""
    if (
        not 2 <= width <= CELLS
        or sizes.ndim != 2
        or sizes.size(1) != 2
        or sizes.dtype not in (torch.int64, torch.int32)
    ):
        raise ValueError("Require one positive question and document length per row")
    q = sizes[:, 0:1].long()
    n = sizes.sum(1, keepdim=True).long()
    torch._assert_async(((sizes > 0).all() & (n <= width).all()), "Invalid reading lengths")
    cols = torch.arange(width, device=sizes.device)[None]
    restored = cols + 1 + (cols >= q).long()
    t = (width + 3 + step - 1) // step * step
    dst = torch.arange(t, device=sizes.device)[None]
    live = dst <= n + 2
    turns = (dst == 0) | (dst == q + 1) | (dst == n + 2)
    role = torch.where(live, torch.where(turns, TURN, GLYPH), PAD)
    src = (dst - 1 - (dst > q + 1).long()).clamp(0, width - 1)
    return src, role, live, restored, cols < n


def blank_question(page):
    """Keep lengths and positions. Erase the optical measurements and all matches."""
    keys, layout, attention, sizes = page
    if attention is not None or layout.size(-1) != SIDE:
        raise ValueError("Require an optical page")
    before = torch.arange(keys.size(1), device=keys.device)[None] < sizes[:, 0, None]
    columns = layout.clone()
    columns[..., 8:] = 0
    return Page(keys.masked_fill(before, 0), columns, None, sizes)


class Quoter(nn.Module):
    def __init__(self, arm, context=None):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown initialization")
        self.arm = arm
        self.encoder = context if context is not None else Context()
        cfg = self.encoder.cfg
        self.early = nn.Linear(SIDE, cfg.channels, bias=False)
        self.late = nn.Linear(SIDE, cfg.restore, bias=False)
        for layer in (self.early, self.late):
            nn.init.normal_(layer.weight, std=0.02)
        small = Configuration(
            channels=cfg.restore,
            stride=1,
            restore=cfg.restore,
            hidden=672,
            heads=4,
            depth=DEPTH,
            groups=CELLS,
        )
        self.blocks = nn.ModuleList([Block(small) for _ in range(DEPTH)])
        self.register_buffer("phase", angles(small), persistent=False)
        self.ends = nn.Sequential(
            nn.LayerNorm(cfg.restore), nn.Dropout(0.1), nn.Linear(cfg.restore, 2 + 2 * INTERACTION)
        )
        nn.init.normal_(self.ends[-1].weight, std=0.02)
        nn.init.zeros_(self.ends[-1].bias)
        self.length = nn.Parameter(-torch.arange(1, INTERVAL + 1).float().log())

    def dimensions(self):
        body = sum(p.numel() for p in self.encoder.parameters())
        total = sum(p.numel() for p in self.parameters())
        return dict(encoder=body, new=total - body, total=total, optics=384, position=SIDE)

    def states(self, page, bank):
        keys, layout, attention, sizes = page
        b, t = keys.shape
        if (
            not 1 <= b <= 32
            or attention is not None
            or layout.shape != (b, t, SIDE)
            or sizes.shape != (b, 2)
            or bank.ndim != 2
            or bank.shape[1] != 384
            or keys.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected positions and optical measurements only")
        src, role, live, dst, valid = frame(sizes, t, self.encoder.cfg.stride)
        torch._assert_async(((keys >= 0) & (keys < len(bank))).all(), "Invalid physical key")
        # A zero index is erased even if a different lookup table is supplied.
        values = bank[keys].float().masked_fill((keys == 0)[..., None], 0)
        marks = layout.float() / 255
        physical = pick(values, src).masked_fill((role != GLYPH)[..., None], 0)
        positions = pick(marks, src).masked_fill((role != GLYPH)[..., None], 0)
        sequence = self.encoder(physical, role, features=self.early(positions), attend=live)
        h = pick(sequence, dst) + self.late(marks)
        for layer in self.blocks:
            h = layer(h, self.phase[:, :, :t], valid[:, None, None, :])
        return h.masked_fill(~valid[..., None], 0)

    def forward(self, page, bank):
        h = self.states(page, bank)
        first, last, left, right = self.ends(h).split((1, 1, INTERACTION, INTERACTION), -1)
        return joint(
            first[..., 0], last[..., 0], left, right, self.length, page.sizes[:, 0], page.sizes.sum(-1)
        )


def restore(arm, pin, *, root=ROOT, device="cpu", file=None):
    net = Quoter(arm)
    root = Path(root).resolve()
    path = asset(root, CARD / ("fit-" + arm + ".json"), pin)
    record = json.loads(path.read_bytes())
    if (
        record.get("format") != "visual-quote/1"
        or record.get("arm") != arm
        or record.get("camera") != CAMERA_SHA
        or record.get("dimensions") != net.dimensions()
        or record.get("updates") != 13575
    ):
        raise ValueError("Inconsistent fit manifest")
    weights = asset(root, record["file"] if file is None else file, record["weights"])
    net.load_state_dict(load_file(str(weights)), strict=True)
    return net.eval().requires_grad_(False).to(device)


def load(pin, arm="pages", *, root=ROOT, device="cpu", file=None, joint=None):
    """Use raw=True on the returned reader for a path without a spelling layer."""
    return Reader(restore(arm, pin, root=root, device=device, file=file), camera(root, device), joint)
