"""An answer field over original page sites, with a shared contextual prior."""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from equisymbol.ink_span import context
from . import observe as v, overlap as ov

WINDOW = 384
GROUP = 16
WIDTH = 192
D = context.D
WINDOWS = (ov.LIMIT + WINDOW - 1) // WINDOW


@dataclass
class Batch:
    page: torch.Tensor
    question: torch.Tensor
    counts: torch.Tensor
    asks: torch.Tensor

    def active(self):
        return (
            torch.arange(self.page.size(1), device=self.page.device)[None, :]
            < self.counts[:, None]
        )

    def widths(self):
        return self.page.size(1) // WINDOW


def lengths(ns):
    n = int(max(ns))
    if not 0 < n <= ov.LIMIT:
        raise ValueError("No legal photograph length")
    return ((n + WINDOW - 1) // WINDOW) * WINDOW


def arrays(xs, pad):
    n = [len(x) for x in xs]
    if not min(n) or max(n) > pad:
        raise ValueError("Missing or oversized stream")
    data = np.zeros((len(xs), pad, v.CHANNELS), np.float32)
    for i, x in enumerate(xs):
        if x.shape[1] != v.CHANNELS:
            raise ValueError("Bad observation")
        data[i, : len(x)] = x
    return data, n


def batch(pages, questions, device):
    if not len(pages) or len(pages) != len(questions):
        raise ValueError("Expected a question for each page")
    n = lengths(list(map(len, pages)))
    m = max(map(len, questions))
    if m > v.QUERY:
        raise ValueError("Question over 96 marks")
    p, counts = arrays(pages, n)
    q, h = arrays(questions, m)
    return Batch(*(torch.as_tensor(x, device=device) for x in (p, q, counts, h)))


def mixture(model, x):
    """Finite projection from physical directions. Missing uses the generic mark."""
    k = v.K
    idx = x[..., :k].long()
    prob = x[..., k : 2 * k]
    n, d = model.directions.shape
    table = torch.cat((model.directions, model.marker[:1]))
    table = torch.index_select(table, 0, torch.where(idx >= 0, idx, n).flatten()).view(
        *idx.shape, d
    )
    return torch.sum(prob[..., None] * table, dim=-2)


def gather(x, slots):
    return x.gather(1, slots[..., None].expand(-1, -1, x.size(2)))


def encode(model, data, spatial=None, hide=None, recovered=None, compact=False):
    """Place the question at each local window head. The answer sites have
    identical absolute positions within a window irrespective of padding.
    """
    chunks = data.widths()
    b = data.page.size(0)
    device = data.page.device
    length = ((WINDOW + data.question.size(1) + 3 + 7) // 8) * 8
    pp = mixture(model, data.page)
    if recovered is not None:
        # On matched sites the training target sees the annotated direction.
        truth = F.embedding(recovered.clamp_min(0), model.directions)
        pp = torch.where((recovered >= 0)[..., None], truth, pp)
    if hide is not None:
        pp = torch.where(hide[..., None], model.marker[3], pp)
    if spatial is not None:
        pp = pp + spatial(data.page[:, :, 2 * v.K :])
    pp = pp.view(-1, WINDOW, D)
    q = mixture(model, data.question).repeat_interleave(chunks, dim=0)
    qn = data.asks.repeat_interleave(chunks)[:, None]
    n = (
        (data.counts[:, None] - WINDOW * torch.arange(chunks, device=device))
        .clamp(0, WINDOW)
        .reshape(-1, 1)
    )
    j = torch.arange(length, device=device)[None, :]
    k = j - 2 - qn
    qm = (j > 0) & (j <= qn)
    pm = (k >= 0) & (k < n)
    sep = torch.where((j == 0)[..., None], model.marker[1], model.marker[2])
    seq = torch.where(
        qm[..., None], q[:, (j - 1).clamp(0, q.size(1) - 1).flatten()], sep
    )
    seq = torch.where(pm[..., None], gather(pp, k.clamp(0, WINDOW - 1)), seq)
    segment = (k >= 0).long()
    live = k <= n
    if not compact:
        x, ends = model.reader(seq, segment, live)
    else:
        body = model.reader
        z = body.initial(seq + body.region(segment) + body.pos.weight[None, :length])
        for block in body.body:
            z = checkpoint(block, z, live[:, None, None, :], use_reentrant=False)
        x, ends = z, body.ends(z).float()
    index = 2 + qn + torch.arange(WINDOW, device=device)[None, :]
    return gather(x, index).view(b, chunks * WINDOW, D), gather(ends, index).view(
        b, chunks * WINDOW, 2
    )


class Exchange(nn.Module):
    """Bidirectional attention across small groups of visual addresses."""

    def __init__(self):
        super().__init__()
        d = WIDTH
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.project = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(d * 4, d)
        )

    def forward(self, x, mask):
        b, n, d = x.shape
        q, k, v0 = (
            self.qkv(self.norm(x))
            .reshape(b, n, 3, 6, d // 6)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        out = F.scaled_dot_product_attention(q, k, v0, attn_mask=mask[:, None, None, :])
        x = x + self.project(out.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x)


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        d = WIDTH
        self.layout = nn.Sequential(
            nn.Linear(v.FEATURES, 96), nn.SiLU(), nn.Linear(96, D)
        )
        nn.init.zeros_(self.layout[-1].weight)
        nn.init.zeros_(self.layout[-1].bias)
        self.local = nn.Sequential(nn.Linear(D + 2, d), nn.LayerNorm(d), nn.GELU())
        self.bias = nn.Embedding((WINDOWS * WINDOW) // GROUP, d)
        nn.init.normal_(self.bias.weight, std=0.02)
        self.expand = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d))
        self.wide = nn.ModuleList(Exchange() for _ in range(3))
        self.decode = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, d),
            nn.LayerNorm(d),
        )
        self.sites = nn.Linear(d, 1)
        nn.init.constant_(self.sites.bias, -3.0)
        self.shape = nn.Linear(d, ov.DIM)
        nn.init.zeros_(self.shape.weight)
        nn.init.zeros_(self.shape.bias)
        table = ov.phi(np.arange(1, ov.LIMIT + 1))
        peak = np.abs(table).max(axis=0)
        self.register_buffer("scale", torch.tensor(peak, dtype=torch.float32))

    def forward(self, hidden, boundary, mask):
        b, n, _ = hidden.size()
        local = self.local(torch.cat((hidden, boundary * 0.1), dim=-1))
        grouped = local.view(b, -1, GROUP, WIDTH)
        keep = mask.reshape(b, -1, GROUP, 1)
        occupied = keep.any(2)
        alive = keep.sum(2).clamp_min(1)
        mean = (grouped * keep).sum(2) / alive
        mode = grouped.masked_fill(~keep, -1e4).amax(2).masked_fill(~occupied, 0.0)
        pool = self.expand(torch.cat((mean, mode), dim=-1))
        pool = pool + self.bias.weight[None, : pool.size(1)]
        for layer in self.wide:
            pool = layer(pool, occupied.squeeze(-1))
        pair = torch.cat((local, pool.repeat_interleave(GROUP, dim=1)), dim=2)
        z = self.decode(pair)
        probability = self.sites(z).squeeze(-1).float()
        signed = self.shape(z).float().tanh() * self.scale
        return probability, signed


class PageReader(nn.Module):
    def __init__(self, prior):
        super().__init__()
        self.prior = prior
        self.field = Field()

    def forward(self, data, hide=None, compact=False):
        h, z = encode(self.prior, data, self.field.layout, hide=hide, compact=compact)
        logits, direction = self.field(h, z, data.active())
        return logits, direction, h


def contiguous(field):
    """Best single contiguous interval under the same size-dependent field.
    Prefer the shorter length, then the earlier starting address.
    """
    n = len(field)
    best = -np.inf
    width = None
    for k, vec in zip(ov.grid(n), ov.phi(ov.grid(n))):
        a = field @ vec
        s = np.concatenate(([0.0], a.cumsum()))
        costs = s[k:] - s[:-k]
        j = int(costs.argmax())
        value = costs[j]
        if value > best:
            first, width, best = j, k, value
    if width is None or not np.isfinite(best):
        raise ArithmeticError("Invalid interval")
    return np.arange(first, first + width)


def decisions(probability, signed, extra=True):
    p = np.asarray(probability, dtype=np.float64)
    v0 = np.asarray(signed, dtype=np.float64)
    if not 1 <= len(p) <= ov.LIMIT or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("Invalid or absent visual posterior")
    field = p[:, None] * v0
    answers = {"grid": ov.select(field).positions}
    if extra:
        answers.update(
            continuous=contiguous(field),
            mean=ov.marginal(p),
            threshold=np.flatnonzero(p > 0.5),
        )
    return answers
