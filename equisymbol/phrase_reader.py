"""Contextual reading on runs of visual marks.

The detector proposes visual addresses. The language model attends at the
group rate. It scores both ends of an answer at the original picture rate.
No string is produced or consumed on this path.
"""

from __future__ import annotations

from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_image_pointer import joint
from radial.stream_selection_input import INTERVAL

D = 384
HEADS = 12
BLOCKS = 6
LOCAL = 96
FACTOR = 32
BOOKS = 96
SLICE = 4
SIZE = 256
SPECIAL = 5


class Field(NamedTuple):
    # Each row contains a pictured question and a pictured passage, end to end.
    words: torch.Tensor  # [B,P] visual phrases
    marks: torch.Tensor  # [B,T] run address and local flags
    optics: torch.Tensor  # [B,T,384]
    layout: torch.Tensor  # [B,T,18] on [0,1]
    sizes: torch.Tensor  # question and passage lengths, without separators


class Codebook(nn.Module):
    def __init__(self, count):
        super().__init__()
        if not SPECIAL < count <= 32768:
            raise ValueError("Expected a compact lexicon")
        self.register_buffer("codes", torch.zeros(count, BOOKS, dtype=torch.uint8))
        self.register_buffer("offset", torch.arange(BOOKS, dtype=torch.int32) * SIZE, persistent=False)
        self.centers = nn.Parameter(torch.empty(BOOKS * SIZE, SLICE))
        self.special = nn.Parameter(torch.empty(SPECIAL, D))
        nn.init.normal_(self.centers, std=0.02)
        nn.init.normal_(self.special, std=0.02)

    def forward(self, words):
        index = self.codes[words].to(torch.int32) + self.offset
        # The integer table is the only lexical storage beyond the centers.
        x = F.embedding(index, self.centers).flatten(-2)
        return torch.where(
            (words < SPECIAL)[..., None], F.embedding(words.clamp_max(SPECIAL - 1), self.special), x
        )


class Block(nn.Module):
    """BERT post-norm block with one contiguous Q/K/V projection."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D)
        self.out = nn.Linear(D, D)
        self.norm = nn.LayerNorm(D, eps=1e-12)
        self.up = nn.Linear(D, 4 * D)
        self.down = nn.Linear(4 * D, D)
        self.norm2 = nn.LayerNorm(D, eps=1e-12)
        self.drop = nn.Dropout(0.1)

    def forward(self, x, visible):
        b, p, d = x.shape
        q, k, v = self.qkv(x).view(b, p, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=visible)
        z = self.norm(x + self.drop(self.out(y.transpose(1, 2).reshape(b, p, d))))
        return self.norm2(z + self.drop(self.down(F.gelu(self.up(z)))))


def distribute(score, local, owner, valid):
    """Split start and end masses among cells of each run.

    For each nonempty run and each column, summing exp(result) over its
    glyphs recovers exp(score). Discard padded cells before normalization.
    This property precedes the length and endpoint interaction terms.
    """
    key = owner[..., None].expand(-1, -1, 2)
    value = local.float().masked_fill(~valid[..., None], -torch.inf)
    mx = torch.full_like(score, -torch.inf, dtype=torch.float32)
    mx.scatter_reduce_(1, key, value.detach(), reduce="amax")
    rel = (value - mx.gather(1, key)).masked_fill(~valid[..., None], -torch.inf)
    z = torch.zeros_like(mx).scatter_add_(1, key, rel.exp())
    return rel + (score.float() - z.clamp_min(1).log()).gather(1, key)


class Selector(nn.Module):
    """One softmax over legal intervals; one index address per physical cell."""

    def __init__(self):
        super().__init__()
        self.region = nn.Linear(D, 2)
        self.state = nn.Linear(D, LOCAL)
        self.normal = nn.LayerNorm(LOCAL)
        self.mix = nn.Linear(3 * LOCAL, LOCAL)
        self.output = nn.Sequential(
            nn.LayerNorm(LOCAL), nn.Dropout(0.1), nn.Linear(LOCAL, 2 + 2 * FACTOR)
        )
        self.length = nn.Parameter(torch.zeros(INTERVAL))
        for layer in (self.output[-1], self.region):
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, field, x, cells, owner, valid):
        semantic = self.state(x).gather(1, owner[..., None].expand(-1, -1, LOCAL))
        z = self.normal(semantic + cells).masked_fill(~valid[..., None], 0)
        strip = F.pad(z, (0, 0, 1, 1)).unfold(1, 3, 1).transpose(-1, -2).flatten(-2)
        h = z + F.gelu(self.mix(strip))
        local, left, right = self.output(h).split((2, FACTOR, FACTOR), -1)
        start, end = distribute(self.region(x), local, owner, valid).unbind(-1)
        return joint(start, end, left, right, self.length, field.sizes[:, 0], field.sizes.sum(-1))


class Reader(nn.Module):
    """Discard the auxiliary blocks completely when exporting the final reader."""

    def __init__(self, count, *, twelve=False):
        super().__init__()
        self.book = Codebook(count)
        self.pixels = nn.Linear(384, LOCAL)
        self.coordinates = nn.Linear(24, LOCAL)
        self.fuse = nn.Linear(LOCAL, D, bias=False)
        nn.init.zeros_(self.fuse.weight)
        self.sequence = nn.Parameter(torch.zeros(512, D))
        self.start = nn.LayerNorm(D, eps=1e-12)
        self.dropout = nn.Dropout(0.1)
        self.layers = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.extra = nn.ModuleList(Block() for _ in range(BLOCKS if twelve else 0))
        self.pick = Selector()

    def features(self, field):
        m = field.marks.long()
        owner = m & 1023
        n = field.sizes
        t = torch.arange(m.size(1), device=m.device)
        active = t[None, :] < n.sum(-1, keepdim=True)
        prompt = t[None, :] < n[:, :1]
        flags = torch.stack([((m >> i) & 1).bool() for i in range(10, 14)] + [prompt, ~prompt], -1)
        geometry = torch.cat((field.layout.float(), flags.float()), -1)
        cells = F.gelu(self.pixels(field.optics.float()) + self.coordinates(geometry))
        return owner, active, cells.masked_fill(~active[..., None], 0)

    def context(self, field, owner, cells, blend):
        words = field.words.long()
        b, p = words.shape
        total = torch.zeros((b, p, LOCAL), device=cells.device, dtype=torch.float32)
        total.scatter_add_(1, owner[..., None].expand_as(cells), cells.float())
        time = torch.arange(p, device=cells.device).clamp_max(511)
        x = self.start(self.book(words) + self.sequence[time] + self.fuse(total))
        x = self.dropout(x)
        keep = (words != 1)[:, None, None, :]
        for i, layer in enumerate(self.layers):
            x = layer(x, keep)
            if blend > 0:
                x = torch.lerp(x, self.extra[i](x, keep), blend)
        return x

    def forward(self, field, blend=0.0):
        if blend < 0.0 or blend > 1.0 or (blend and not self.extra):
            raise ValueError("Unknown depth transition")
        owner, active, cells = self.features(field)
        x = self.context(field, owner, cells, blend)
        return self.pick(field, x, cells, owner, active)

    def inventory(self):
        if len(self.extra):
            raise ValueError("Cannot deploy the training stack")
        groups = {k: sum(p.numel() for p in module.parameters()) for k, module in self.named_children()}
        groups["sequence"] = self.sequence.numel()
        assert sum(groups.values()) == sum(p.numel() for p in self.parameters())
        return dict(floating=sum(groups.values()), assignments=self.book.codes.numel(), groups=groups)
