"""Whole-question reading at the boundary of the frozen causal stack.

Only request states may communicate in both directions. No answer tokens, query
targets or future steps participate. A different loss head lives in research/.
"""

from __future__ import annotations
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from . import network


def valid_mask(x, lengths, *, left):
    """Independent of the width of an answer appended on the right at training."""
    if (
        x.ndim != 3
        or len(lengths) != x.shape[0]
        or not lengths
        or not all(isinstance(n, int) and 0 < n <= x.size(1) for n in lengths)
    ):
        raise ValueError("Every row needs a nonempty, complete question")
    n = torch.as_tensor(lengths, device=x.device)[:, None]
    indices = torch.arange(x.size(1), device=x.device)[None, :]
    return indices >= x.size(1) - n if left else indices < n


def heads(x, h):
    return x.unflatten(-1, (h, x.shape[-1] // h)).transpose(1, 2)


def attend(q, k, v, mask, h):
    y = F.scaled_dot_product_attention(
        heads(q, h), heads(k, h), heads(v, h), attn_mask=mask[:, None, None, :]
    )
    return y.transpose(1, 2).flatten(2)


class Look(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.heads = h
        self.attn = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.mix = nn.Linear(d, d, bias=False)
        self.ff = nn.LayerNorm(d)
        self.pair = nn.Linear(d, 4 * d, bias=False)
        self.back = nn.Linear(2 * d, d, bias=False)

    def forward(self, x, mask):
        q, k, v = self.qkv(self.attn(x)).chunk(3, -1)
        x = x + self.mix(attend(q, k, v, mask, self.heads))
        a, b = self.pair(self.ff(x)).chunk(2, -1)
        x = x + self.back(F.silu(a) * b)
        return x.masked_fill(~mask.unsqueeze(-1), 0)


class SecondLook(nn.Module):
    """A compact residual from a complete, possibly padded photo prompt."""

    def __init__(self, width=2048, d=192, h=6):
        super().__init__()
        if h <= 0 or d <= 0 or d % h:
            raise ValueError("Uneven heads")
        self.project = nn.Linear(width, d, bias=False)
        self.place = nn.Linear(16, d, bias=False)
        self.layers = nn.ModuleList(Look(d, h) for _ in range(2))
        self.norm = nn.LayerNorm(d)
        self.write = nn.Linear(d, width, bias=False)
        nn.init.zeros_(self.write.weight)
        self.register_buffer(
            "freq",
            torch.pi * 2 ** torch.arange(8, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x, lengths, *, left=False):
        mask = valid_mask(x, lengths, left=left)
        valid = mask.unsqueeze(-1)
        seq = mask.cumsum(1).float() - 0.5
        phase = (seq / mask.sum(1, keepdim=True)).unsqueeze(-1) * self.freq
        pos = torch.cat((phase.sin(), phase.cos()), -1)
        photo = x.float().masked_fill(~valid, 0.0)
        rms = photo.square().mean(-1, keepdim=True).sqrt()
        z = self.project(photo / rms.clamp_min(1e-6)) + self.place(pos)
        for layer in self.layers:
            z = layer(z, mask)
        z = self.norm(z).masked_fill(~valid, 0.0)
        # This bound applies before rounding to the frozen model's input type.
        change = 0.25 * rms * torch.tanh(self.write(z).float())
        out = torch.where(valid, (photo + change).to(x.dtype), x)
        return out, z, mask


class PhotoUpdate:
    """Combine one immutable decoder update with a single bidirectional read.

    Bind lengths to the actual unpadded prompts of this one batch. As with the
    underlying update the caller holds the trunk lock throughout generation.
    """

    def __init__(self, base, reader, lengths):
        self.base = base
        self.reader = reader
        self.lengths = tuple(lengths)

    @contextmanager
    def apply_to(self, trunk):
        index = network.cut_index(trunk, network.BLOCKS)
        layer = trunk.language_model.layers[index]
        if self.reader.training:
            raise ValueError("Expected an evaluation reader")
        used = False

        def prefill(module, args):
            nonlocal used
            x = args[0]
            if used or len(self.lengths) != x.size(0) or max(self.lengths) != x.size(1):
                raise ValueError("Expected the first, left-padded prompt only")
            used = True
            # Remove before doing any computation, so it cannot touch decoding.
            handle.remove()
            out = self.reader(x, self.lengths, left=True)[0]
            return (out, *args[1:])

        with self.base.apply_to(trunk):
            handle = layer.register_forward_pre_hook(prefill)
            try:
                yield
                if not used:
                    raise RuntimeError("Reader never reached the prompt")
            finally:
                handle.remove()
