"""A fixed language scaffold at visual-run resolution.

Weights from deepset/xlm-roberta-large-squad2, CC BY 4.0. We gather only
the projected vocabulary, combine the QKV matrices, discard pooling,
interpolate long positions and expose three internal representations.
No Unicode tokenizer, character decoding or text input in this module.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file


D = 1024
DEPTH = 24
HEADS = 16
TAPS = (12, 18, 24)
V = 32768
RELEASE = "dafe59921a75cdffc06ed3ad6e45c581b22b85cc"
WEIGHTS = "576193300af48c0c1094085190d071fc55e22acf336343ca996d63a3839bb957"
DEFAULT = (
    Path.home()
    / ".cache/huggingface/hub/models--deepset--xlm-roberta-large-squad2/snapshots"
    / RELEASE
    / "model.safetensors"
)


def require(path, stamp):
    h = sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    if h.hexdigest() != stamp:
        raise ValueError("Changed language asset")
    return Path(path)


class Reading(NamedTuple):
    state: tuple[torch.Tensor, ...]
    raw: torch.Tensor


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D)
        self.out = nn.Linear(D, D)
        self.norm = nn.LayerNorm(D, eps=1e-5)
        self.up = nn.Linear(D, 4 * D)
        self.down = nn.Linear(4 * D, D)
        self.norm2 = nn.LayerNorm(D, eps=1e-5)

    def forward(self, x, keep):
        b, t, d = x.shape
        typ = self.out.weight.dtype
        a = self.qkv(x.to(typ)).reshape(b, t, 3, HEADS, d // HEADS)
        q, k, v = a.permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        x = self.norm(x + self.out(z.transpose(1, 2).reshape(b, t, d)).float())
        z = self.down(F.gelu(self.up(x.to(typ))))
        return self.norm2(x + z.float())


def positions(lengths, width):
    # XLM-R has 512 usable positions starting at index two.
    i = torch.arange(width, device=lengths.device)
    reach = (lengths - 1).float().clamp_min(511)[:, None]
    loc = (i[None, :].float() * 511 / reach).clamp(max=511)
    return loc.floor().long() + 2, torch.frac(loc)


def visual_rows(ids):
    if ids.shape != (V,) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Expected one visual version of each entry")
    if (
        (ids < 0).any()
        or (ids >= 250002).any()
        or len(set(ids.tolist())) != V
        or ids[:5].tolist() != [0, 1, 2, 3, 6]
    ):
        raise ValueError("Unverified visual vocabulary")
    return torch.from_numpy(ids.astype(np.int64))


ASSIGNMENT = "9faaa9e803ccf2d67aaf1da24eeaa8816dce994d30319c02244c18bcb6cb5dfb"


class Prior(nn.Module):
    def __init__(self):
        super().__init__()
        self.book = nn.Embedding(V, D)
        self.pos = nn.Embedding(514, D)
        self.segment = nn.Embedding(1, D)
        self.norm = nn.LayerNorm(D, eps=1e-5)
        self.layers = nn.ModuleList(Layer() for _ in range(DEPTH))
        self.qa = nn.Linear(D, 2)

    @torch.no_grad()
    def forward(self, words):
        used = words.ne(1)
        keep = used[:, None, None, :]
        low, part = positions(used.sum(1), words.shape[1])
        position = torch.lerp(
            self.pos(low), self.pos((low + 1).clamp_max(513)), part[..., None]
        )
        x = self.norm((self.book(words) + self.segment.weight[0]) + position)
        results = []
        for depth, layer in enumerate(self.layers, 1):
            x = layer(x, keep)
            if depth in TAPS:
                results.append(x)
        return Reading(tuple(results), self.qa(x))

    @classmethod
    @torch.no_grad()
    def load(cls, assignment, *, device="cpu", weights=DEFAULT, fast=True):
        device = torch.device(device)
        src = load_file(str(require(weights, WEIGHTS)))
        ids = visual_rows(np.load(require(assignment, ASSIGNMENT), allow_pickle=False))
        here = "roberta.embeddings."
        state = {
            "book.weight": src.pop(here + "word_embeddings.weight").index_select(
                0, ids
            ),
            "pos.weight": src.pop(here + "position_embeddings.weight"),
            "segment.weight": src.pop(here + "token_type_embeddings.weight"),
        }
        for part in ("weight", "bias"):
            state["norm." + part] = src.pop(here + "LayerNorm." + part)
            state["qa." + part] = src.pop("qa_outputs." + part)
            src.pop("roberta.pooler.dense." + part)
            for i in range(DEPTH):
                old = "roberta.encoder.layer." + str(i) + "."
                new = "layers." + str(i) + "."
                state[new + "qkv." + part] = torch.cat(
                    [
                        src.pop(old + "attention.self." + p + "." + part)
                        for p in ("query", "key", "value")
                    ]
                )
                for target, source in [
                    ("out", "attention.output.dense"),
                    ("norm", "attention.output.LayerNorm"),
                    ("up", "intermediate.dense"),
                    ("down", "output.dense"),
                    ("norm2", "output.LayerNorm"),
                ]:
                    state[new + target + "." + part] = src.pop(
                        old + source + "." + part
                    )
        if src:
            raise ValueError("Unexpected weights")
        with torch.device("meta"):
            module = cls()
        reduced = fast and device.type == "cuda"
        for key, v in state.items():
            is_linear = key.startswith("layers.") and ".norm" not in key
            state[key] = v.to(
                device=device,
                dtype=torch.bfloat16 if reduced and is_linear else torch.float32,
            )
        module.load_state_dict(state, assign=True, strict=True)
        return module.eval().requires_grad_(False)
