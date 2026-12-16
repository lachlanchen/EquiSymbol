"""A single learned distribution over the addresses of a whole document."""

from __future__ import annotations
from typing import NamedTuple
import torch
from torch import nn

from radial.stream_image_pointer import Page, CELLS
from radial.stream_visual_encoder import GLYPH, pick
from radial.stream_visual_quotation import frame
from .context_reader import ContextReader
from . import scan_intervals as pool, scan_plane as plane


ARMS = ("spatial", "flat", "original")
BATCH = 16
EXTRA = 1920


class Field(NamedTuple):
    keys: torch.Tensor
    marks: torch.Tensor
    xy: torch.Tensor
    sizes: torch.Tensor

    def to(self, device):
        return Field(*(x.to(device, non_blocking=True) for x in self))


class Spatial(nn.Module):
    """Reuse the recurrent glyph reader. Inject only the measured page geometry."""

    def __init__(self, reader, arm):
        super().__init__()
        if not isinstance(reader, ContextReader) or arm not in ARMS:
            raise ValueError("Use the shared reader and a known geometry condition")
        self.arm = arm
        self.base = reader
        cfg = reader.encoder.cfg
        self.before = nn.Linear(plane.DIM, cfg.channels, bias=False)
        self.after = nn.Linear(plane.DIM, cfg.restore, bias=False)
        nn.init.zeros_(self.before.weight)
        nn.init.zeros_(self.after.weight)
        if self.before.weight.numel() + self.after.weight.numel() != EXTRA:
            raise ValueError("Unexpected spatial budget")

    def states(self, f, bank):
        keys, marks, xy, sizes = f
        if self.arm == "original":
            return self.base.states(Page(keys, marks, None, sizes), bank)
        b, t = keys.shape
        if (
            not 1 <= b <= 32
            or marks.shape != (b, t, 18)
            or xy.shape != (b, t, plane.DIM)
            or bank.ndim != 2
            or bank.size(1) != 384
            or sizes.shape != (b, 2)
        ):
            raise ValueError("Inconsistent scan tensors")
        net = self.base
        src, role, live, dst, valid = frame(sizes, t, net.encoder.cfg.stride)
        torch._assert_async(((keys >= 0) & (keys < len(bank))).all(), "Unmeasured picture")
        physical = bank[keys].float().masked_fill((keys == 0)[..., None], 0)
        places = marks.float() / 255
        coordinates = xy.float() / 127
        if self.arm == "flat":
            coordinates = torch.cat((torch.zeros_like(coordinates[..., :4]), coordinates[..., 4:]), -1)
        visible = role == GLYPH
        ink = pick(physical, src).masked_fill(~visible[..., None], 0)
        loc = pick(places, src).masked_fill(~visible[..., None], 0)
        shape = pick(coordinates, src).masked_fill(~visible[..., None], 0)
        offset = net.early(loc) + self.before(shape)
        result = net.encoder(ink, role, features=offset, attend=live)
        h = pick(result, dst) + net.late(places) + self.after(coordinates)
        for layer in net.blocks:
            h = layer(h, net.phase[:, :, :t], valid[:, None, None, :])
        return h.masked_fill(~valid[..., None], 0.0)

    def forward(self, f, bank):
        return self.base.answer(self.states(f, bank), f.sizes)


def collate(items):
    count = len(items)
    t = max(len(x[0]) for x in items)
    width = min(CELLS, 32 * ((t + 31) // 32))
    keys = torch.zeros((count, width), dtype=torch.int32)
    marks = torch.zeros((count, width, 18), dtype=torch.uint8)
    box = torch.zeros((count, width, plane.DIM), dtype=torch.int8)
    sizes = torch.empty((count, 2), dtype=torch.long)
    for i, (a, b, c, shape, _, _) in enumerate(items):
        if sum(shape) != len(a) or len(a) > width:
            raise ValueError("Bad field size")
        keys[i, : len(a)] = torch.as_tensor(a)
        marks[i, : len(b)] = torch.as_tensor(b)
        box[i, : len(c)] = torch.as_tensor(c)
        sizes[i] = torch.tensor(shape)
    return Field(keys, marks, box, sizes)


@torch.inference_mode()
def infer(model, bank, query, document, *, erased=False):
    """Compute all legal scores. Pool views before taking a maximum."""
    if model.training or len(document) < 1:
        raise ValueError("A restored reader and a nonempty stream are required")
    windows = pool.Windows(len(query), len(document))
    fields = list(plane.fields(query, document, erased=erased))

    def scores():
        for i in range(0, len(fields), BATCH):
            batch = collate(fields[i : i + BATCH]).to(bank.device)
            # Public decoding uses FP32 across all windows.
            y = model(batch, bank).float()
            yield from y.cpu().numpy()

    return pool.select(windows, scores())
