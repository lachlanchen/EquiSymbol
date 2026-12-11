"""EquiSymbol's independently initialized visual and textual causal decoder."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from radial.block import Block

ASSETS = Path(__file__).resolve().parents[1] / "models/native-glyph"
SIZE = (384, 160)
EOS = 2


@dataclass(frozen=True)
class Config:
    width: int = 512
    layers: int = 8
    heads: int = 8
    context: int = 512
    rank: int = 32


def codec():
    return Tokenizer.from_file(str(ASSETS / "tokenizer.json"))


def prompt_ids(tok, messages):
    ids = []
    for role, text in messages:
        ids += [1] + tok.encode(role+"\n"+text, add_special_tokens=False).ids + [EOS]
    return ids + [1] + tok.encode("assistant\n", add_special_tokens=False).ids


def image_tensor(pic):
    thumb = ImageOps.contain(ImageOps.exif_transpose(pic).convert("L"), SIZE, Image.Resampling.LANCZOS)
    canvas = Image.new("L", SIZE, 255)
    canvas.paste(thumb, ((SIZE[0]-thumb.width)//2, (SIZE[1]-thumb.height)//2))
    return torch.from_numpy(255-np.asarray(canvas))[None]


class NativeGlyphLM(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.words = nn.Embedding(6400, d)
        self.glyph = nn.Linear(128, d, bias=False)
        self.patch = nn.Conv2d(1, d, 16, stride=16)
        self.image_pos = nn.Parameter(torch.empty(1, (SIZE[0]//16)*(SIZE[1]//16), d))
        self.pos = nn.Embedding(cfg.context, d)
        self.layers = nn.Sequential(*(Block(d, cfg.heads) for _ in range(cfg.layers)))
        self.norm = nn.LayerNorm(d)
        self.root = nn.Linear(d, 100, bias=False)
        self.slot = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, cfg.rank, bias=False)
        self.address = nn.Parameter(torch.empty(100, 64, cfg.rank))
        self.ink_head = nn.Linear(d, 128)
        self.register_buffer("alphabet", torch.zeros(6400, 128, dtype=torch.uint8))
        self.apply(self._reset)
        for p in (self.image_pos, self.address):
            nn.init.normal_(p, std=.02)
        for layer in self.layers:
            for linear in (layer.proj, layer.ff[-1]):
                nn.init.normal_(linear.weight, std=.02/(2*cfg.layers)**.5)

    @staticmethod
    def _reset(module):
        if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv2d)):
            nn.init.normal_(module.weight, std=.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def hidden(self, ids, image=None):
        n = ids.shape[1]
        h = self.words(ids) + self.pos(torch.arange(n, device=ids.device))
        h = h + self.glyph(self.alphabet[ids].float()/255)
        if image is not None:
            patches = self.patch(image.float()/255).flatten(2).transpose(1, 2)
            h = torch.cat((patches+self.image_pos, h), dim=1)
        return self.norm(self.layers(h)[:, -n:])

    def conditional(self, h, groups):
        keys = self.address[groups]
        correction = (self.query(h).unsqueeze(-2) * keys).sum(-1)
        return self.slot(h) + correction

    def distribution(self, h):
        local = self.slot(h).unsqueeze(-2) + torch.einsum("...r,gsr->...gs", self.query(h), self.address)
        return (self.root(h).float().log_softmax(-1).unsqueeze(-1) +
                local.float().log_softmax(-1)).flatten(-2)

    def loss(self, ids, labels, image=None):
        keep = labels >= 0
        h = self.hidden(ids, image)[keep]
        y = labels[keep]
        group, slot = y//64, y%64
        nll = F.cross_entropy(self.root(h).float(), group) + F.cross_entropy(self.conditional(h, group).float(), slot)
        ink = self.alphabet[y[::4]].float()/255
        visible = ink.sum(-1)>0
        auxiliary = F.binary_cross_entropy_with_logits(self.ink_head(h[::4]).float(), ink, reduction="none").mean(-1)
        return nll, (auxiliary*visible).sum()/visible.sum().clamp(min=1)

    @torch.inference_mode()
    def reply(self, tok, messages, image=None, limit=64):
        if not 1 <= limit <= 256:
            raise ValueError("Choose 1–256 generated tokens")
        device = self.words.weight.device
        ids = prompt_ids(tok, messages)
        picture = None if image is None else image_tensor(image)[None].to(device)
        output, ink = [], []
        stopped = False
        for _ in range(limit):
            x = torch.tensor([ids[-self.cfg.context:]],device=device)
            h = self.hidden(x, picture)[:, -1]
            symbol = int(self.distribution(h).argmax(-1))
            if symbol == EOS:
                stopped = True
                break
            ink.append((255*self.ink_head(h).sigmoid()).round().to(torch.uint8).cpu().numpy().reshape(8,16))
            output.append(symbol)
            ids.append(symbol)
        strip = 255-np.concatenate(ink,axis=1) if ink else np.full((8,1),255,np.uint8)
        return dict(text=tok.decode(output,skip_special_tokens=False),ids=output,stop="eos" if stopped else "limit"), Image.fromarray(strip)
