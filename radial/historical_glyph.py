"""Predict one historical glyph from modern ink and a requested catalogue category."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
import torch
from torch import nn
from torch.nn import functional as F

STAGES = ("oracle", "bronze", "spring_autumn", "warring_states", "seal", "clerical")
LABELS = ("甲骨文", "金文", "春秋文字", "战国文字", "篆书", "隶书")
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
MODEL = Path("models/historical-glyph")
SIZE = 32


@lru_cache(maxsize=1)
def font():
    with TTFont(FONT, fontNumber=2) as t:
        points = set(t.getBestCmap())
    return ImageFont.truetype(str(FONT), size=60, index=2), points


def modern(head):
    face, points = font()
    if len(head) != 1 or ord(head) not in points:
        raise ValueError("A single character covered by the modern font is required.")
    im = Image.new("L", (100, 100))
    ImageDraw.Draw(im).text((8, 4), head, fill=255, font=face)
    if not im.getbbox():
        raise ValueError("The modern glyph is empty.")
    cut = im.crop(im.getbbox())
    cut.thumbnail((30, 30), Image.Resampling.LANCZOS)
    out = Image.new("L", (SIZE, SIZE))
    out.paste(cut, ((SIZE-cut.width)//2, (SIZE-cut.height)//2))
    return np.asarray(out).copy()


def target_ink(bits):
    ink = np.unpackbits(np.frombuffer(bits, dtype=np.uint8)).reshape(32, 2, 32, 2)
    return (ink.sum(axis=(1, 3)) >= 2).astype(np.uint8)


def tiles(x):
    """Top-left, top-right, bottom-left and bottom-right as one optical symbol."""
    return F.pixel_unshuffle(x.float().unsqueeze(1), 2).long()


def symbols(x):
    b = tiles(x)
    return b[:, 0] + 2*b[:, 1] + 4*b[:, 2] + 8*b[:, 3]


class GlyphHead(nn.Module):
    def __init__(self, mode="symbols"):
        super().__init__()
        if mode not in ("symbols", "binary"):
            raise ValueError(mode)
        self.mode = mode
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(1024, 512), nn.LayerNorm(512), nn.GELU(),
                                     nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU())
        self.stages = nn.Embedding(len(STAGES), 1024)
        self.project = nn.Linear(512, 16*16*12)
        self.refine = nn.Sequential(nn.Conv2d(16, 48, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(48, 32, 3, padding=1), nn.GELU())
        self.out = nn.Conv2d(32, 16 if mode=="symbols" else 4, 1)

    def forward(self, ink, stage):
        h = self.encoder(ink)
        scale, shift = self.stages(stage).chunk(2, dim=1)
        spatial = self.project(h*(1+scale)+shift).reshape(-1, 12, 16, 16)
        skip = F.pixel_unshuffle(ink.unsqueeze(1), 2)
        return self.out(self.refine(torch.cat((spatial, skip), dim=1)))

    def draw(self, ink, stage):
        logits = self(ink, stage)
        if self.mode == "symbols":
            codes = logits.argmax(1)
            bits = torch.stack([(codes >> k) & 1 for k in range(4)], dim=1)
        else:
            bits = logits > 0
        return F.pixel_shuffle(bits.float(), 2)[:, 0].to(torch.uint8)


def restore(mode="symbols"):
    from safetensors.torch import load_file
    net = GlyphHead(mode)
    net.load_state_dict(load_file(str(MODEL / (mode+".safetensors"))))
    return net.eval()
