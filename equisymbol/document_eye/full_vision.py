"""Context before optical truncation, with the same return addresses and page reader.

The weights here never see the question, lexical identities, answer flags or
the original five candidates. A piece ends at a page boundary or after 128
consecutive observed marks. Hidden observations cannot enter the residual.
"""

from __future__ import annotations
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from equisymbol import code
from . import retina, observe


PIECE = 128
SIZE = 7900
WIDTH = 192
DETAIL = 384
D = 96
KINDS = ("local", "context", "predict", "code")


def lattice(count=SIZE):
    """Eight 13-vertex regular simplexes in orthogonal 12-spaces.

    Column j of a Helmert contrast has j+1 matching positive entries
    and the single negative entry cancelling their sum. The columns are
    orthonormal and annihilate the vector of all ones.
    """
    if not 1 <= count <= code.CAPACITY:
        raise ValueError("Invalid visual alphabet size")
    base = code.BASE
    vertices = np.zeros((base, base - 1), dtype=np.float64)
    for j in range(1, base):
        vertices[:j, j - 1] = 1
        vertices[j, j - 1] = -j
        vertices[:, j - 1] /= sqrt(j * (j + 1))
    vertices *= sqrt(base / ((base - 1) * code.WIDTH))
    digits = code.encode(np.arange(count))
    return torch.from_numpy(vertices[digits].reshape(count, D).astype(np.float32))


def quantize(values):
    """Per-site signed bytes plus the largest absolute coordinate."""
    peak = values.abs().amax(-1, keepdim=True)
    raw = 127.0 * (values / peak.clamp_min(1.0e-30))
    return raw.round().clamp(-127, 127).to(torch.int8), peak


def restore(raw, peak):
    return raw.float() * (peak.float() / 127.0)


def features(fovea, gray):
    """Read precisely the two frozen projections, before the bank operation."""
    if fovea.training:
        raise ValueError("Use fixed normalization statistics")
    rect = retina.normalize(gray.float())[:, None].contiguous(
        memory_format=torch.channels_last
    )
    stem = fovea.trunk(rect).squeeze(2)
    eye = fovea.point(stem)[:, :, 3:5].mean(-1)
    high = fovea.residual[:-1](stem)
    low = F.normalize((eye + fovea.residual[-1](high)).float(), dim=-1)
    return low, F.normalize(high.float(), dim=-1)


def acquire(fovea, image, boxes, batch=768):
    device = next(fovea.parameters()).device
    x = torch.as_tensor(observe.luminance(image), device=device)
    rect = torch.as_tensor(boxes, dtype=torch.float32, device=device)
    if not len(rect):
        return x.new_empty((0, D), dtype=torch.float32), x.new_empty(
            (0, DETAIL), dtype=torch.float32
        )
    values = [features(fovea, retina.sample(x, p)) for p in rect.split(batch)]
    return tuple(torch.cat(v) for v in zip(*values, strict=True))


def assemble(first, second, geometry):
    """Retain two independent scales and avoid the final label projection."""
    pieces = []
    for x in (first, second):
        raw, peak = quantize(x)
        pieces.append(restore(raw, peak))
    return torch.cat((*pieces, geometry.float()), dim=-1)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.combine = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 2 * WIDTH),
            nn.GELU(),
            nn.Linear(2 * WIDTH, WIDTH),
        )

    def forward(self, x, attend, local):
        q, k, v = (
            self.qkv(self.norm(x))
            .view(*x.shape[:2], 3, 3, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        if local:
            f = v
        else:
            f = F.scaled_dot_product_attention(q, k, v, attn_mask=attend)
        h = x + self.combine(f.transpose(1, 2).reshape(x.shape))
        return h + self.ff(h)


class Reader(nn.Module):
    def __init__(self, method, bank=None):
        super().__init__()
        if method not in KINDS:
            raise ValueError("Unknown optical head")
        self.kind = method
        if method == "code":
            bank = lattice()
        if bank is None or tuple(bank.shape) != (SIZE, D):
            raise ValueError("Need one 96-vector per original optical direction")
        self.register_buffer("bank", bank.detach().float(), persistent=False)
        self.observe = nn.Linear(D + DETAIL, WIDTH)
        self.coordinates = nn.Linear(observe.FEATURES, WIDTH, bias=False)
        self.missing = nn.Parameter(torch.zeros(WIDTH))
        self.place = nn.Parameter(torch.empty(PIECE, WIDTH))
        self.stack = nn.ModuleList(Layer() for _ in range(4))
        self.last = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, D)
        self.target = nn.Linear(WIDTH, D)
        nn.init.normal_(self.place, std=0.01)

    def codes(self, x, valid, hidden=None):
        if (
            x.ndim != 3
            or x.shape[-1] != D + DETAIL + observe.FEATURES
            or x.size(1) > PIECE
            or x.shape[:2] != valid.shape
            or valid.dtype != torch.bool
        ):
            raise ValueError("Use complete optical observations and a live mask")
        picture = self.observe(x[..., : D + DETAIL])
        if hidden is not None:
            if hidden.shape != valid.shape or hidden.dtype != torch.bool:
                raise ValueError("Wrong hidden sites")
            picture = torch.where(
                hidden[..., None], self.missing.to(picture.dtype), picture
            )
        g = self.coordinates(x[..., D + DETAIL :])
        z = picture + g + self.place[None, : x.size(1)].to(g.dtype)
        mask = valid[:, None, None, :]
        for layer in self.stack:
            z = layer(z, mask, self.kind == "local")
        return self.last(z)

    def forward(self, x, valid, hidden=None):
        z = self.codes(x, valid, hidden)
        return F.normalize(self.query(z).float(), dim=-1), F.normalize(
            self.target(z).float(), dim=-1
        )

    def logits(self, queries):
        return (queries.float() @ self.bank.T) * 32


@torch.inference_mode()
def page_queries(learner, inputs):
    n = len(inputs)
    if not 0 < n <= observe.LIMIT:
        raise ValueError("Expected visible page sites")
    extra = (-n) % PIECE
    batch = F.pad(inputs, (0, 0, 0, extra)).view(-1, PIECE, inputs.shape[-1])
    valid = (torch.arange(n + extra, device=batch.device) < n).reshape(batch.shape[:2])
    z = learner.codes(batch, valid)
    return F.normalize(learner.query(z).reshape(-1, D)[:n].float(), dim=-1)


def first(scores, k=observe.K):
    """Pick k scores, retaining lowest direction indices in ties."""
    top = scores.topk(k + 1, dim=-1)
    ties = (top.values[:, 1:] == top.values[:, :-1]).any(-1).nonzero().flatten()
    ids = top.indices[:, :k].contiguous()
    if len(ties):
        exact = scores.index_select(0, ties).argsort(
            dim=1, descending=True, stable=True
        )
        ids.index_copy_(0, ties, exact[:, :k])
    return scores.gather(1, ids), ids


@torch.inference_mode()
def read(learner, x, temperature):
    """Produce the interface of observe.View.marks without any OCR text."""
    if learner.training or not 0 < temperature <= 100:
        raise ValueError("Expected a calibrated, frozen reader")
    if len(x) == 0:
        return observe.blank(0)
    values = [first(learner.logits(q)) for q in page_queries(learner, x).split(768)]
    scores, indices = (torch.cat(v).cpu().numpy() for v in zip(*values, strict=True))
    marks = observe.posterior(scores, indices, temperature)
    marks[:, 2 * observe.K :] = x[:, -observe.FEATURES :].cpu().numpy()
    return marks
