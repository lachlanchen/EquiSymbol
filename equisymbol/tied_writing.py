"""A visual page and a causal writing history use the same eight matrix sets."""

from __future__ import annotations
from dataclasses import replace
from hashlib import sha256
import json
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load, save

from radial.ilm import small_pen
from radial.stream_visible_reply import Configuration, Writer
from radial.stream_visual_encoder import Context, rotate

CFG = Configuration()
WIDTH = CFG.width
RANK = 32
DEPTH = CFG.depth
BODY = ("qkv", "mix", "gate", "finish")
META = dict(schema="equisymbol/tied-writing/1", teacher=small_pen.WEIGHTS)
PAGE_SIZE = 2335872
PEN_SIZE = 18959718


class Difference(nn.Module):
    """Add a rank-bounded matrix on a single path. Both paths train the base."""

    def __init__(self, cols, rows):
        super().__init__()
        self.down = nn.Linear(cols, RANK, bias=False)
        self.up = nn.Linear(RANK, rows, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x, matrix):
        # Materialize the sum once per page. No shadow copy of the large weights.
        return F.linear(x, matrix.weight + self.up.weight @ self.down.weight)


class View(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.LayerNorm(WIDTH, bias=False)
        self.second = nn.LayerNorm(WIDTH, bias=False)
        self.qkv = Difference(WIDTH, 3 * WIDTH)
        self.mix = Difference(WIDTH, WIDTH)
        self.gate = Difference(WIDTH, 2 * CFG.hidden)
        self.finish = Difference(CFG.hidden, WIDTH)

    def forward(self, layer, x, cs, valid):
        b, n, d = x.shape
        q, k, v = self.qkv(self.first(x), layer.qkv).reshape(b, n, 3, CFG.heads, -1).unbind(2)
        cs = cs.to(q.dtype)
        ctx = F.scaled_dot_product_attention(
            rotate(q, cs).transpose(1, 2),
            rotate(k, cs).transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=valid,
        )
        x = x + self.mix(ctx.transpose(1, 2).reshape(b, n, d), layer.mix)
        g, u = self.gate(self.second(x), layer.gate).chunk(2, -1)
        return x + self.finish(F.silu(g) * u, layer.finish)


class Paper(Context):
    def __init__(self):
        # Retain the original four 128-wide optical vectors and the local bypass.
        super().__init__(replace(CFG.page, depth=1))
        self.layers = nn.ModuleList(View() for _ in range(DEPTH))
        self.project = nn.Linear(self.cfg.width, WIDTH, bias=False)
        self.finish = nn.LayerNorm(WIDTH)
        self.separate = nn.Linear(WIDTH, self.cfg.stride * self.cfg.restore, bias=False)
        self.sources = ()

    def forward(self, glyphs, roles, *, features=None, attend=None):
        x = self.images(glyphs, roles)
        if features is not None:
            if features.shape != x.shape:
                raise ValueError("Mismatched feature positions")
            x = x + features.to(x.dtype)
        b, n, _ = x.shape
        stride = self.cfg.stride
        if not n or n % stride or n > self.cfg.groups * stride:
            raise ValueError("Need complete four-mark groups within the page budget")
        valid = None
        if attend is not None:
            if attend.shape != roles.shape or attend.dtype != torch.bool:
                raise ValueError("Expected one boolean per position")
            valid = attend.reshape(b, -1, stride).any(-1)[:, None, None, :]
        h = self.project(x.reshape(b, n // stride, -1))
        cs = self.angle[:, :, : n // stride]
        for layer, part in zip(self.sources, self.layers, strict=True):
            h = part(layer, h, cs, valid)
        return self.out(self.separate(self.finish(h)).reshape(b, n, -1) + self.skip(x))


def new(bank):
    net = Writer(CFG, context=Paper(), canvas=small_pen.model.glyph_law.Shared(bank))
    # Sole owner is net.layers. A tuple preserves identity under deepcopy and
    # keeps the base matrices out of the page state dictionary.
    net.page.sources = tuple(net.layers)
    check(net)
    return net


def check(net):
    if (
        net.cfg != CFG
        or not isinstance(net.page, Paper)
        or tuple(net.layers) != net.page.sources
        or len(set(net.layers)) != DEPTH
    ):
        raise ValueError("Require all eight shared blocks")
    hidden = [p.untyped_storage().data_ptr() for _, p in net.named_parameters(remove_duplicate=False)]
    sizes = net.sizes()
    if (
        len(hidden) != len(set(hidden))
        or sizes["page"] != PAGE_SIZE
        or sizes["total"] != PEN_SIZE
        or set(dict(net.named_parameters())) != set(net.state_dict())
    ):
        raise ValueError("Unexpected or duplicated writer parameters")
    return sizes


@torch.no_grad()
def factor(w):
    if w.shape != (CFG.page.stride * CFG.page.restore, CFG.page.width) or w.device.type != "cpu":
        raise ValueError("Expected original full-precision CPU separation map")
    # The sign of each row is arbitrary. Make its largest coordinate positive.
    _, s, basis = torch.linalg.svd(w.double(), full_matrices=False)
    v = basis[:WIDTH].contiguous()
    col = v.abs().argmax(-1, keepdim=True)
    v = v * v.gather(1, col).sign()
    return v.float(), (w.double() @ v.T).float(), s


@torch.no_grad()
def inherit(net, teacher):
    check(net)
    if teacher.cfg != CFG or teacher.sizes()["total"] != 54683238:
        raise ValueError("Expected original complete writer")
    for name, mod in net.named_children():
        if name != "page":
            mod.load_state_dict(getattr(teacher, name).state_dict(), strict=True)
    for name in ("optical", "special", "skip", "out"):
        getattr(net.page, name).load_state_dict(getattr(teacher.page, name).state_dict(), strict=True)
    for view, block in zip(net.page.layers, net.layers, strict=True):
        view.first.weight.copy_(block.norm.weight)
        view.second.weight.copy_(block.norm2.weight)
        for name in BODY:
            getattr(view, name).up.weight.zero_()
    w = teacher.page.separate.weight
    v, u, s = factor(w)
    net.page.project.weight.copy_(v)
    net.page.separate.weight.copy_(u)
    net.page.finish.reset_parameters()
    p = v.double()
    err = float((w.double() - u.double() @ p).square().sum())
    tail = float(s[WIDTH:].square().sum())
    orth = float((p @ p.T - torch.eye(WIDTH)).abs().max())
    if orth >= 1e-6 or abs(err - tail) >= 1e-6 * float(s.square().sum()):
        raise ArithmeticError("Separation map initialization failed")
    return dict(orthogonality=orth, loss=err, tail=tail, total=float(s.square().sum()), rank=WIDTH)


def pack(net):
    check(net)
    return save({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, metadata=META)


def restore(blob, digest, bank, device="cpu"):
    if not isinstance(blob, bytes) or sha256(blob).hexdigest() != digest:
        raise ValueError("Unauthenticated visual weights")
    n = int.from_bytes(blob[:8], "little")
    if not 0 < n <= min(len(blob) - 8, 2**20) or json.loads(blob[8 : 8 + n]).get("__metadata__") != META:
        raise ValueError("Unexpected architecture")
    values = load(blob)
    with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
        net = new(bank)
        expected = net.state_dict()
        if values.keys() != expected.keys():
            raise ValueError("Mismatched state")
        for name, v in values.items():
            if (
                v.shape != expected[name].shape
                or v.dtype != expected[name].dtype
                or not torch.isfinite(v).all()
            ):
                raise ValueError("Invalid parameter " + name)
        net.load_state_dict(values, strict=True)
        net = net.to(device).eval().requires_grad_(False)
        check(net)
        return net
