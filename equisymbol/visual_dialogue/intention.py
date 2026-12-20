"""Interpret a pictured request using only states preceding the first mark.

The policy never receives a transcript, a book result, a target or a candidate
sequence. The same state extractor can supervise other visual-action heads.
"""

from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path

from safetensors.torch import load
import torch
from torch import nn
from torch.nn import functional as F

from . import network, prompt

LAYERS = (12, 18, 24)
WIDTH = 2048
HIDDEN = 256
ACTIONS = ("ordinary", "forward", "reverse")
THRESHOLD = 0.8


def end(x, index):
    if x.ndim != 3 or len(index) != len(x):
        raise ValueError("Expected one final prompt position per question")
    return x[torch.arange(len(index), device=x.device), index].detach()


@torch.inference_mode()
def states(trunk, prompts, *, layers=LAYERS):
    """Read different length questions in one right-padded causal batch.

    Gather before leaving each inspected layer so no full sequence is kept.
    Invoked synchronously under the session lock in the interactive reader.
    """
    if trunk.training or any(p.requires_grad for p in trunk.parameters()):
        raise ValueError("The shared model is frozen")
    if not prompts or len(set(layers)) != len(layers):
        raise ValueError("Empty batch or repeated tap")
    inputs, lengths, _ = prompt.batch(trunk, prompts, device=trunk.device)
    index = torch.tensor(lengths, device=trunk.device) - 1
    seen = []

    def capture(layer, args):
        seen.append((id(layer), end(args[0], index)))

    blocks = [trunk.language_model.layers[k] for k in layers]
    with ExitStack() as scope:
        for block in blocks:
            scope.callback(block.register_forward_pre_hook(capture).remove)
        x = network.full(trunk, inputs).last_hidden_state
    if [k for k, _ in seen] != list(map(id, blocks)):
        raise RuntimeError("The reader did not visit every measurement once")
    return torch.stack([t for _, t in seen] + [end(x, index)], 1)


def printed(proc, image):
    plane = prompt.Plane.prepare(proc, image, prompt.ASK)
    return prompt.Prompt(
        prompt.script(proc.tokenizer, [None, prompt.SINGLE], [plane.length]), (plane,)
    )


def scaled(z):
    if z.ndim != 3:
        raise ValueError("Tap stack should be batch by depth by width")
    return (F.normalize(z.float(), dim=-1) * math.sqrt(z.shape[-1])).flatten(1)


@dataclass(frozen=True)
class Decision:
    distribution: tuple[float, float, float]

    def __post_init__(self):
        if (
            len(self.distribution) != 3
            or not all(0 <= p <= 1 for p in self.distribution)
            or abs(sum(self.distribution) - 1) > 2e-6
        ):
            raise ValueError("Invalid action distribution")

    @property
    def reverse(self):
        return self.distribution[2] > self.distribution[1]

    @property
    def action(self):
        return (
            ACTIONS[1 + int(self.reverse)]
            if sum(self.distribution[1:]) >= THRESHOLD
            else ACTIONS[0]
        )

    def record(self):
        return {
            "action": self.action,
            "reverse": self.reverse,
            "probabilities": self.distribution,
        }


class Intent(nn.Module):
    def __init__(self, width=WIDTH, hidden=HIDDEN):
        super().__init__()
        dim = (1 + len(LAYERS)) * width
        self.register_buffer("centre", torch.zeros(dim))
        self.input = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.1))
        self.output = nn.Linear(hidden, len(ACTIONS))

    def forward(self, values):
        h = self.input((scaled(values) - self.centre).clamp(-6, 6))
        return self.output(h), h

    @torch.inference_mode()
    def decide(self, values):
        if self.training:
            raise ValueError("Use a fixed reader at inference")
        scores = self(values.to(self.centre.device))[0].softmax(-1)
        return [Decision(tuple(p)) for p in scores.tolist()]

    @classmethod
    def restore(cls, path, digest, device="cpu"):
        raw = Path(path).read_bytes()
        if not digest or sha256(raw).hexdigest() != digest:
            raise ValueError("Unverified policy checkpoint")
        tensors = load(raw)
        if not all(
            t.dtype == torch.float32 and torch.isfinite(t).all()
            for t in tensors.values()
        ):
            raise ValueError("Malformed action head")
        model = cls()
        model.load_state_dict(tensors, strict=True)
        return model.eval().requires_grad_(False).to(device)

    @torch.inference_mode()
    def read(self, shared, photo):
        with shared.lock:
            query = printed(shared.proc, photo)
            return self.decide(states(shared.trunk, [query]))[0]
