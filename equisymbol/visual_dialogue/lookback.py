"""A causal look back at the page before every piece of a visual reply.

The page supplies only frozen hidden states, with no transcription or boxes.
The same probability vector that is reported as evidence weights the residual
read by the last language blocks. Other attention paths remain active.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from . import network, prompt

SOURCE = 18
LOOK = 25
RANK = 8
LATENT = 128
TEMPERATURE_INVERSE = 16.0


def span(ids, count):
    """The first image must precede the first decision. Ignore later images."""
    first = ids.index(prompt.IMAGE_ID)
    end = first + count
    if (
        count < 1
        or end >= len(ids)
        or any(n != prompt.IMAGE_ID for n in ids[first:end])
        or ids[end] == prompt.IMAGE_ID
    ):
        raise ValueError("Expected the complete first image and a subsequent request")
    return first, end


def rms(x):
    return x.float().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def robust(x):
    return (x.float() / rms(x)).clamp(-5, 5)


@dataclass
class Memory:
    values: torch.Tensor
    valid: torch.Tensor
    keys: torch.Tensor


@dataclass
class Reading:
    probabilities: torch.Tensor
    log_probabilities: torch.Tensor
    feature: torch.Tensor
    delta: torch.Tensor


class Look(nn.Module):
    def __init__(self, width, channels=LATENT):
        super().__init__()
        self.query = nn.Linear(width, channels, bias=False)
        self.key = nn.Linear(width, channels, bias=False)
        self.value = nn.Linear(width, channels, bias=False)
        self.write = nn.Linear(channels, width, bias=False)
        nn.init.zeros_(self.write.weight)

    def store(self, x, bounds):
        """Read only first-image rows, once. Padding cannot enter the statistics."""
        if (
            x.ndim != 3
            or len(x) != len(bounds)
            or any(not 0 <= a < b <= x.size(1) for a, b in bounds)
        ):
            raise ValueError("Missing image positions")
        n = max(b - a for a, b in bounds)
        cells = nn.utils.rnn.pad_sequence(
            [row[a:b] for row, (a, b) in zip(x.detach(), bounds, strict=True)],
            batch_first=True,
        )
        length = torch.tensor([b - a for a, b in bounds], device=x.device)
        valid = torch.arange(n, device=x.device)[None, :] < length[:, None]
        v = robust(cells)
        mean = v.sum(1, keepdim=True) / length[:, None, None]
        centered = (v - mean) * valid[:, :, None]
        scale = (centered.square().mean(-1).sum(-1) / length).clamp_min(1e-6).sqrt()
        values = centered / scale[:, None, None]
        keys = F.normalize(self.key(values), dim=-1, eps=1e-6)
        return Memory(values, valid, keys)

    def forward(self, h, memory):
        q = F.normalize(self.query(robust(h)), dim=-1, eps=1e-6)
        scores = TEMPERATURE_INVERSE * (q @ memory.keys.transpose(-1, -2))
        logp = F.log_softmax(
            scores.masked_fill(~memory.valid[:, None, :], -torch.inf), dim=-1
        )
        p = logp.exp()
        feature = p @ memory.values
        delta = rms(h).detach() * self.write(self.value(feature))
        return Reading(p, logp, feature, delta)

    def act(self, h, memory, *, mute=False):
        observation = self(h, memory)
        return h if mute else (h.float() + observation.delta).to(h.dtype), observation


class Update(nn.Module):
    def __init__(self, trunk):
        super().__init__()
        self.writer = network.Update(trunk, rank=RANK)
        if self.writer.begin != SOURCE or len(trunk.language_model.layers) <= LOOK:
            raise ValueError("Requires the original 28-block trunk")
        self.look = Look(trunk.language_model.embed_tokens.embedding_dim)

    def observe(self, prompts, *, mute=False):
        return Route(self, prompts, mute=mute)


class Route:
    """One set of left-padded prompts, then single steps with the original cache."""

    def __init__(self, update, prompts, *, mute):
        self.update = update
        self.mute = mute
        self.width = max(len(p.ids) for p in prompts)
        self.bounds = []
        for p in prompts:
            if not p.planes:
                raise ValueError("A page is required")
            left = self.width - len(p.ids)
            a, b = span(p.ids, p.planes[0].length)
            self.bounds.append((left + a, left + b))
        self.history = []
        self.memory = None
        self.used = False

    def _capture(self, block, args):
        states = args[0]
        if self.memory is None:
            if states.shape[1] != self.width:
                raise ValueError("Need a fresh prefix with a complete page")
            self.memory = self.update.look.store(states, self.bounds)
        elif states.shape[1] != 1:
            raise ValueError("Do not reuse one evidence stream for a different request")

    def _apply(self, block, args):
        h = args[0]
        if self.memory is None:
            raise RuntimeError("No visual memory")
        changed, view = self.update.look.act(h[:, -1:], self.memory, mute=self.mute)
        self.history.append(view.probabilities[:, 0].detach())
        if self.mute:
            return None
        h = changed if h.size(1) == 1 else torch.cat((h[:, :-1], changed), 1)
        return (h, *args[1:])

    @contextmanager
    def apply_to(self, trunk):
        """Acquire the model's lock outside this scope. Hooks are short lived."""
        if self.used:
            raise RuntimeError("Use one new route per reply")
        if torch.is_grad_enabled() or self.update.training:
            raise RuntimeError("Use inference only")
        self.used = True
        layers = trunk.language_model.layers
        with self.update.writer.apply_to(trunk):
            capture = layers[SOURCE].register_forward_pre_hook(self._capture)
            try:
                inject = layers[LOOK].register_forward_pre_hook(self._apply)
                try:
                    yield self
                finally:
                    inject.remove()
            finally:
                capture.remove()
                self.memory = None

    def traces(self, lengths):
        """Trim batch padding, including decisions after the row's real stop."""
        if len(lengths) != len(self.bounds) or any(
            n < 1 or n > len(self.history) for n in lengths
        ):
            raise ValueError("Incomplete decision ledger")
        values = torch.stack(self.history, dim=1).cpu()
        return [
            values[i, :n, : b - a].numpy().copy()
            for i, ((a, b), n) in enumerate(zip(self.bounds, lengths, strict=True))
        ]
