"""Single-picture, repeated-question execution with stable physical runs.

The model still receives the original cropped evidence. A run denotes
one consecutive piece of the picture, including any leading white mark.
Only the six-block point reader is supported.
"""

from __future__ import annotations

from copy import copy

import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_image_pointer import joint
from .phrase_reader import BLOCKS, FACTOR, LOCAL
from .line_packing import prepared
from .page_inquiries import Engine


def lengths(owner, active, width):
    """The lexer orders runs. The last run also owns the zero padding here."""
    # All additions are exact integer counts. No nonzero cell is moved.
    slot = owner.masked_fill(~active, width - 1)
    out = torch.zeros((owner.shape[0], width), dtype=torch.int32, device=owner.device)
    return out.scatter_add_(1, slot, torch.ones_like(slot, dtype=torch.int32))


def reduce_by_run(values, n, kind="sum"):
    # Constructed on device from a full row of indices. Every row of n
    # sums to values.size(1), even in the graph's empty warmup buckets.
    return torch.segment_reduce(values.float().contiguous(), kind, lengths=n, axis=1, unsafe=True)


def split(score, local, owners, active, sizes):
    addresses = owners[:, :, None].expand(-1, -1, 2)
    x = local.float().masked_fill(~active[:, :, None], -torch.inf)
    maximum = reduce_by_run(x, sizes, "max")
    delta = (x - maximum.gather(1, addresses)).masked_fill(~active[:, :, None], -torch.inf)
    weight = reduce_by_run(delta.exp(), sizes)
    return delta + (score.float() - weight.clamp_min(1).log()).gather(1, addresses)


class RunOrder(nn.Module):
    """Inference-only. The input comes from the immutable phrase lexicon."""

    def __init__(self, reader):
        super().__init__()
        if (
            len(reader.extra)
            or len(reader.layers) != BLOCKS
            or reader.training
            or any(p.requires_grad for p in reader.parameters())
        ):
            raise ValueError("Require the frozen six-block reader")
        self.reader = reader

    def forward(self, field):
        r = self.reader
        idx, active, cells = r.features(field)
        tokens = field.words.long()
        count = lengths(idx, active, tokens.size(1))
        total = reduce_by_run(cells, count)
        time = torch.arange(tokens.size(1), device=tokens.device).clamp_max(511)
        x = r.start(r.book(tokens) + r.sequence[time] + r.fuse(total))
        live = (tokens != 1)[:, None, None, :]
        for layer in r.layers:
            x = layer(x, live)
        select = r.pick
        context = select.state(x).gather(1, idx[..., None].expand(-1, -1, LOCAL))
        z = select.normal(context + cells).masked_fill(~active[:, :, None], 0)
        strip = F.pad(z, (0, 0, 1, 1)).unfold(1, 3, 1).transpose(-1, -2).flatten(-2)
        xh = z + F.gelu(select.mix(strip))
        scores, left, right = select.output(xh).split((2, FACTOR, FACTOR), -1)
        a, b = split(select.region(x), scores, idx, active, count).unbind(-1)
        return joint(a, b, left, right, select.length, field.sizes[:, 0], field.sizes.sum(-1))


class Schedule(Engine):
    """Each open page owns only the same optical packet as Engine.

    There is no shared mutable inference state with the argument's
    execution or camera. The original model remains available.
    """

    @torch.inference_mode()
    def __init__(self, base):
        if base.device.type != "cuda":
            raise ValueError("Use the ordinary CPU reader without recorded graphs")
        planned = copy(base)
        # Preserve the original camera including every crop and input conversion.
        execution = prepared(base.attention)
        execution.net = RunOrder(execution.net).eval()
        # The original attention may own additional compiled views. Its
        # general path needs to use these very same weights.
        execution.buffers = {}
        planned.attention = execution
        self.prepared_bytes = sum(
            p.numel() * p.element_size()
            for module in execution.net.modules()
            if isinstance(module, nn.Linear)
            for p in module.parameters(recurse=False)
        )
        super().__init__(planned)
