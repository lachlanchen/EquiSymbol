"""Incremental execution for the frozen strip model.

A new page makes a new History. No address or generated mark is reused
between requests. The beam here contains exactly one visible prefix.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from . import glyph_composition as g
from .measured_ink import OPTICAL, Title
from .strip_writer import Writer
from .book_composer import Volumes


class Step(NamedTuple):
    number: int
    current: torch.Tensor


class History:
    """Per-article state, allocated only inside a generation call."""

    def __init__(self, engine, field):
        self.field = field
        self.engine = engine
        self.step = 0
        b = field.values.shape[0]
        self.key = []
        self.value = []
        self.read = []
        for block in engine.dec:
            k, v = map(g.heads, block.context(field.values).chunk(2, -1))
            self.read.append((k, v))
            size = (b, g.NHEAD, g.STEPS, g.D // g.NHEAD)
            self.key.append(k.new_empty(size))
            self.value.append(v.new_empty(size))
        self.phase = g.rotary(field.values.new_empty(1, g.STEPS, 0))

    def advance(self, step):
        model = self.engine
        n = self.step
        x = step.current
        if step.number != n or n >= g.STEPS or x.shape != (self.field.values.shape[0], 1, g.D):
            raise ValueError("Expected the next visible step, once per batch")
        phase = tuple(a[n : n + 1] for a in self.phase)
        valid = self.field.valid[:, None, None, :]
        for j, block in enumerate(model.dec):
            q, k, v = map(g.heads, block.self_qkv(x).chunk(3, -1))
            self.key[j][:, :, n : n + 1].copy_(g.rotate(k, phase))
            self.value[j][:, :, n : n + 1].copy_(v)
            # No triangular mask: all and only valid past keys are in the slice.
            prior = g.attention(
                g.rotate(q, phase), self.key[j][:, :, : n + 1], self.value[j][:, :, : n + 1]
            )
            x = x + block.out(prior)
            ctx = g.attention(g.heads(block.query(x)), *self.read[j], mask=valid)
            x = x + block.join(ctx)
            x = x + block.ff(x)
        y = model.ready(x)
        query = model.queries(y).view(len(y), 1, 3, g.KEY).transpose(1, 2)
        z = (query @ self.field.keys.transpose(-2, -1)).transpose(1, 2)
        self.step += 1
        return g.Scores(g.bounded(model.gate(y)), g.bounded(z * (g.KEY**-0.5)))


class Decoder(nn.Module):
    """Status and outputs use the original Writer interface."""

    def __init__(self, model):
        super().__init__()
        if (
            not isinstance(model, g.Composer)
            or model.training
            or any(p.requires_grad for p in model.parameters())
        ):
            raise ValueError("Use a frozen strip model")
        self.model = model
        self.eval()

    def encode(self, observations, lengths):
        if self.training or self.model.training or torch.is_grad_enabled():
            raise RuntimeError("Incremental execution is for inference only")
        return History(self.model, self.model.encode(observations, lengths))

    def visible(self, samples, widths):
        n = widths.shape[1]
        batch = widths.shape[0]
        if samples.shape[:2] != widths.shape or n >= g.STEPS:
            raise ValueError("Incomplete strip history or generation cap")
        # Previous emissions were already projected at their original steps.
        x = (
            self.model.visible(samples[:, -1:], widths[:, -1:])[:, -1:]
            if n
            else self.model.start.expand(batch, 1, -1)
        )
        return Step(n, x)

    def decode(self, history, visible, *, last=False):
        if history.engine is not self.model or not last:
            raise ValueError("Request the next prediction from this decoder")
        return history.advance(visible)


class Incremental(Writer):
    """Reuse the same action resolver, address trace and physical rendering."""

    def __init__(self, writer, table):
        if table.signature != OPTICAL:
            raise ValueError("Unexpected optical measurements")
        super().__init__(Decoder(writer.net), writer.eye, writer.literals)
        self.table = table

    def observe(self, inputs, n):
        index = {}
        address = np.zeros((len(inputs), n), dtype=np.int32)
        for i, x in enumerate(inputs):
            address[i, : len(x)] = [index.setdefault(c, len(index)) for c in x.cells]
        literal = [index.setdefault(c, len(index)) for c in self.literals]
        optical, _ = self.table.lookup(self.eye, list(index))
        whole = optical[torch.as_tensor(address, dtype=torch.long)]
        sizes = torch.tensor([len(x) for x in inputs], device=self.device)
        return self.net.encode(whole.to(self.device), sizes), whole, optical[literal]


def accelerate(volumes, table, *, titles=True, writing=True):
    """Construct a new execution view. Never mutate the original modules."""
    return Volumes(
        Incremental(volumes.writer, table) if writing else volumes.writer,
        Title(volumes.selector, table) if titles else volumes.selector,
        volumes.joint,
    )
