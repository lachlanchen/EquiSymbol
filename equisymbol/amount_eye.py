"""Read five consecutive visual questions, defer or point to two prior amounts.

The patch bank is a local optimization. Integer indices address pixels only.
There is no spelling input or learned code table for question characters.
"""

from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from . import amount_calculation as amt

SIDE = 16
WIDTH = 256
HISTORY = 4
LEVELS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98)


@lru_cache(maxsize=1024)
def patch(w, h, rgba):
    tile = Image.frombytes("RGBA", (w, h), rgba)
    tile = Image.alpha_composite(Image.new("RGBA", (w, h), "white"), tile)
    return tile.convert("L").resize((SIDE, SIDE), Image.Resampling.LANCZOS).tobytes()


class Pages:
    """One copy of each distinct reduced visual tile in this minibank."""

    def __init__(self):
        self.ids = {}
        self.rows = [()]
        self.sheets = []

    def append(self, folio):
        cells = folio.cells
        if not 0 < len(cells) <= WIDTH:
            raise ValueError("The question reader requires 1 to 256 glyphs")
        data = []
        for x in cells:
            a = patch(x.width, x.height, x.rgba)
            data.append(self.ids.setdefault(a, len(self.ids) + 1))
        self.rows.append(tuple(data))
        return len(self.rows) - 1

    def window(self, indices):
        indices = list(indices)[-(HISTORY + 1) :]
        sample = [0] * (HISTORY + 1 - len(indices)) + indices
        if not indices or not all(0 < i < len(self.rows) for i in indices):
            raise ValueError("A current question is required")
        self.sheets.append(sample)

    def build(self, device="cpu"):
        # Zero is padding. A genuine white patch still has a visible position.
        bank = torch.frombuffer(
            bytearray(bytes([255]) * (SIDE * SIDE) + b"".join(self.ids)),
            dtype=torch.uint8,
        )
        px = 1 - bank.view(-1, SIDE * SIDE).to(device).float() / 255.0
        width = max(map(len, self.rows))
        grid = torch.tensor(
            [row + (0,) * (width - len(row)) for row in self.rows],
            dtype=torch.long,
            device=device,
        )
        positions = torch.tensor(self.sheets, dtype=torch.long, device=device)
        return px, grid, positions


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.pixel = nn.Sequential(
            nn.Linear(SIDE * SIDE, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 48)
        )
        self.first = nn.Conv1d(48, 64, 5, padding=2)
        self.layers = nn.ModuleList(
            [nn.Conv1d(64, 64, 5, padding="same", dilation=k) for k in (1, 2, 3)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(64) for _ in self.layers])
        self.pack = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 96), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear((96 + 1) * (HISTORY + 1), 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, len(amt.ACTIONS)),
        )

    def encode(self, pixels, rows):
        # Feature pooling excludes all padding, including the padded question.
        valid = rows.ne(0)[:, None]
        a = self.pixel(pixels)[rows].transpose(1, 2) * valid
        x = F.gelu(self.first(a)) * valid
        for norm, layer in zip(self.norms, self.layers):
            residual = layer(x)
            correction = F.gelu(norm(residual.transpose(1, 2))).transpose(1, 2)
            x = (x + correction) * valid
        maximum = x.masked_fill(~valid, -1e4).amax(-1).masked_fill(~valid.any(-1), 0)
        mean = x.sum(-1) / valid.sum(-1).clamp(min=1)
        return self.pack(torch.cat([maximum, mean], dim=-1))

    def forward(self, pixels, grid, positions, *, current=False):
        batch, t = positions.shape
        if t != HISTORY + 1:
            raise ValueError("Bad number of slots")
        present = positions.ne(0).unsqueeze(-1)
        if current:
            positions = positions.clone()
            positions[:, :-1] = 0
        rows = grid[positions.flatten()]
        states = self.encode(pixels, rows).reshape(batch, t, -1)
        usable = present
        if current:
            usable = present.clone()
            usable[:, :-1] = False
        grouped = torch.cat([states * usable, present.to(states.dtype)], dim=-1)
        return self.head(grouped.flatten(1))


def loss(scores, accepted):
    scores = scores.float()
    return (
        scores.logsumexp(-1) - scores.masked_fill(~accepted, -torch.inf).logsumexp(-1)
    ).mean()


def select(probs, answers, threshold):
    """Run only the modal program. No redistribution after a refusal."""
    p, k = probs.max(0)
    candidate = int(k)
    confidence = float(p)
    trace = None
    if not candidate:
        why = "writer"
    elif confidence < threshold:
        why = "threshold"
    else:
        trace = amt.execute(candidate, answers)
        why = "program" if trace is not None else "unavailable"
    return dict(action=candidate, probability=confidence, decision=why, program=trace)


class Eye:
    def __init__(self, model, mode, threshold):
        if mode not in ("current", "context") or threshold not in LEVELS:
            raise ValueError("Bad model configuration")
        self.mode = mode
        self.threshold = threshold
        self.model = model.eval()
        self.device = next(model.parameters()).device

    @classmethod
    def load(cls, path, pin, mode, threshold, device="cpu"):
        from safetensors.torch import load

        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("Unexpected reader weights")
        net = Reader()
        net.load_state_dict(load(raw), strict=True)
        return cls(net.to(device), mode, threshold)

    @torch.inference_mode()
    def read(self, questions, answers):
        if len(questions) != len(answers) + 1:
            raise ValueError("Answers must precede the new question in order")
        if len(answers) < 2:
            return dict(action=0, probability=None, decision="too_early", program=None)
        frames = questions[-(HISTORY + 1) :]
        if any(not 0 < len(f.cells) <= WIDTH for f in frames):
            return dict(action=0, probability=None, decision="width", program=None)
        paper = Pages()
        paper.window(paper.append(x) for x in frames)
        logits = self.model(*paper.build(self.device), current=self.mode == "current")
        probs = logits[0].float().softmax(-1)
        if not torch.isfinite(probs).all():
            raise ArithmeticError("Nonfinite posterior")
        return select(probs, answers, self.threshold)
