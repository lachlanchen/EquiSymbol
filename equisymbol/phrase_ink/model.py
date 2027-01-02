"""Query and value learning at the top of a local causal visual reader."""

import torch
from torch import nn
from torch.nn import functional as F
from equisymbol.following_ink.model import Shape, Layer, Writer, norm


class Residual(nn.Module):
    """Keep one large projection and learn two separate low-rank changes."""

    def __init__(self, shape, main, rank):
        super().__init__()
        self.main = main
        width = shape.width
        self.query = shape.head * shape.heads
        self.kv = shape.head * shape.kv
        self.enabled = True
        self.q1 = nn.Linear(width, rank, bias=False)
        self.q2 = nn.Linear(rank, self.query, bias=False)
        self.v1 = nn.Linear(width, rank, bias=False)
        self.v2 = nn.Linear(rank, self.kv, bias=False)

    def reset(self):
        self.q1.reset_parameters()
        self.v1.reset_parameters()
        nn.init.zeros_(self.q2.weight)
        nn.init.zeros_(self.v2.weight)

    def forward(self, h):
        out = self.main(h)
        if not self.enabled:
            return out

        def add(one, two):
            v = F.linear(h, one.weight.to(h.dtype))
            return 2 * F.linear(v, two.weight.to(h.dtype))

        x, k, v = out.split((self.query, self.kv, self.kv), -1)
        return torch.cat((x + add(self.q1, self.q2), k, v + add(self.v1, self.v2)), -1)


def dimensions(abc):
    return Shape(
        abc.width,
        width=2560,
        hidden=9728,
        layers=36,
        heads=32,
        kv=8,
        head=128,
        choices=abc.count,
        theta=5000000.0,
    )


class Reader(nn.Module):
    geometry = Writer.geometry
    hidden = Writer.hidden

    def __init__(self, shape, rank=8):
        super().__init__()
        self.shape = shape
        self.embedding = nn.Embedding(shape.rows, shape.width)
        self.layers = nn.ModuleList(Layer(shape) for i in range(shape.layers))
        self.output = nn.Parameter(torch.ones(shape.width))
        self.requires_grad_(False)
        for layer in self.layers[len(self.layers) // 2 :]:
            layer.qkv = Residual(shape, layer.qkv, rank)
        self.geometry()

    def reset_delta(self):
        for block in self.deltas():
            block.reset()

    def deltas(self):
        return (m.qkv for m in self.layers if isinstance(m.qkv, Residual))

    def enable(self, active):
        for block in self.deltas():
            block.enabled = bool(active)

    def delta_state(self):
        return {
            n: p.detach().cpu().contiguous()
            for n, p in self.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def load_delta(self, state):
        params = {n: p for n, p in self.named_parameters() if p.requires_grad}
        if state.keys() != params.keys():
            raise ValueError("Incomplete delta")
        for k, t in state.items():
            p = params[k]
            if p.shape != t.shape or t.dtype != p.dtype or not torch.isfinite(t).all():
                raise ValueError("Invalid matrix")
            p.copy_(t)

    def representation(self, h):
        return norm(h, self.output)

    def head(self, h):
        return F.linear(h, self.embedding.weight[: self.shape.choices])

    def forward(self, ids, rows):
        values, _ = self.hidden(ids)
        return self.head(values.flatten(0, 1).index_select(0, rows)).float()

    def count(self):
        table = self.embedding.weight.numel()
        new = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return dict(
            active=total,
            adapted=new,
            body=total - new - table,
            table=table,
            base=total - new - table + self.shape.width * 151936,
        )
