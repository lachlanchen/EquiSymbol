"""Read glyphs in context while keeping their pixels separate from any address.

For a fixed alphabet only legal complete addresses receive a logit. The
projection factorisation changes parameter sharing, not the categorical law.
"""

import torch
from torch import nn
from torch.nn import functional as F

FIELD = 193
DEPTH = 3
HIDDEN = 192
LENGTH = 192
FEATURES = 384
CENTRAL = 128
MEASURE = 48
MODES = ("dense", "field", "mentor")
NAMES = ("reference", *MODES)


def codes(n):
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= FIELD**2:
        raise ValueError("Alphabet size outside the field")
    i = torch.arange(n)
    a, b = i // FIELD, i % FIELD
    return torch.stack((a, b, (a + b) % FIELD, (a + 2 * b) % FIELD), 1)


class Head(nn.Module):
    def __init__(self, symbols, compact):
        super().__init__()
        index = codes(symbols) + torch.arange(4) * FIELD
        self.register_buffer("index", index if compact else None, persistent=False)
        rows = 4 * FIELD if compact else symbols
        self.weight = nn.Parameter(torch.empty(rows, HIDDEN))
        self.bias = nn.Parameter(torch.zeros(rows))
        nn.init.normal_(self.weight, std=0.008)

    def expand(self):
        if self.index is None:
            return self.weight, self.bias
        # No four-way gather on the large batch by alphabet logit matrix.
        w = F.embedding(self.index, self.weight).sum(1) * 0.5
        return w, self.bias[self.index].sum(1) * 0.5

    def forward(self, h, central, bank):
        weight, bias = self.expand()
        # One concatenated matrix product, including the common visual reference.
        q = torch.cat((h, central.to(h.dtype) * MEASURE), dim=-1)
        k = torch.cat((weight, bank.to(weight.dtype)), dim=1)
        return F.linear(q, k, bias)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.LayerNorm(HIDDEN)
        self.project = nn.Linear(HIDDEN, 3 * HIDDEN, bias=False)
        self.out = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.local = nn.Sequential(
            nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, 3 * HIDDEN), nn.GELU(), nn.Linear(3 * HIDDEN, HIDDEN)
        )

    def forward(self, z, key):
        n, t, d = z.shape
        q, k, v = self.project(self.inp(z)).view(n, t, 3, 3, d // 3).permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=key)
        z = z + self.out(x.transpose(1, 2).reshape(n, t, d))
        return z + self.local(z)


class Layer(nn.Module):
    def __init__(self, symbols, mode, *, training_projection=False):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown projection")
        self.mode = mode
        self.symbols = symbols
        self.project = nn.Sequential(nn.Linear(FEATURES, HIDDEN), nn.LayerNorm(HIDDEN))
        self.position = nn.Parameter(torch.empty(LENGTH, HIDDEN))
        nn.init.normal_(self.position, std=0.08)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(HIDDEN)
        self.head = Head(symbols, mode != "dense")
        self.aux = nn.Linear(HIDDEN, CENTRAL) if mode == "mentor" and training_projection else None

    def contextual(self, x, keep=None):
        if x.ndim != 3 or x.shape[-1] != FEATURES or not 1 <= x.size(1) <= LENGTH:
            raise ValueError("Requires ordered cell observations")
        z = self.project(x)
        z = z + self.position[: x.size(1)].to(z.dtype)
        key = None if keep is None else keep[:, None, None, :]
        for block in self.blocks:
            z = block(z, key)
        return self.norm(z)

    def forward(self, x, bank, keep=None):
        h = self.contextual(x, keep)
        return self.head(h, x[..., :CENTRAL], bank)

    def deployed(self):
        return {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not k.startswith("aux.")
        }

    def sizes(self):
        ps = sum(p.numel() for p in self.parameters())
        head = sum(p.numel() for p in self.head.parameters())
        aux = sum(p.numel() for p in self.aux.parameters()) if self.aux is not None else 0
        return dict(trainable=ps, served=ps - aux, shared=ps - head - aux, head=head, auxiliary=aux)
