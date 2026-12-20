"""Observer for the evidence in a model's own picture-writing steps.

Only the first prompt sees the source. Adjacent states already exist, including
the state predicting the end of a completed answer. The final decision at a
length cap has no following state. Never synthesize one from reference text.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load

from . import lookback as eye, visual_quote as v, ink


class Projection(nn.Module):
    """Position distributions in the actual visual grid, one per writing step."""

    def __init__(self, width=2048, features=64, *, paired=True):
        super().__init__()
        self.paired = paired
        self.query = nn.Linear(width * (2 if paired else 1), features, bias=False)
        self.key = nn.Linear(width, features, bias=False)

    def forward(self, states, centered, valid):
        # states: pages × presentations × decisions × width
        if states.ndim != 4 or states.shape[2] < 2:
            raise ValueError("Expected one pair of neighboring states or more")
        s = eye.robust(states)
        before = s[:, :, :-1]
        inputs = torch.cat((before, s[:, :, 1:]), -1) if self.paired else before
        q = F.normalize(self.query(inputs), dim=-1, eps=1e-6)
        k = F.normalize(self.key(centered), dim=-1, eps=1e-6)
        dots = q.flatten(1, 2) @ k.transpose(-1, -2)
        logp = F.log_softmax(
            (16 * dots).masked_fill(~valid[:, None, :], -torch.inf), dim=-1
        )
        return logp.unflatten(1, q.shape[1:3])

    @classmethod
    def restore(cls, path, expected, device, *, paired=True):
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Mismatched alignment file")
        net = cls(paired=paired)
        state = load(raw)
        if any(
            t.dtype != torch.float32 or not t.isfinite().all() for t in state.values()
        ):
            raise ValueError("Nonfinite or unsupported weights")
        net.load_state_dict(state, strict=True)
        return net.eval().requires_grad_(False).to(device)


@dataclass(frozen=True)
class States:
    """Transient single-turn views. No second reader pass and no glyph decoding."""

    page: torch.Tensor
    steps: torch.Tensor

    def maps(self, heads):
        if self.steps.shape[0] < 2:
            return {k: None for k in heads}
        page = self.page.unsqueeze(0)
        valid = torch.ones(page.shape[:2], dtype=torch.bool, device=page.device)
        h = v.center(page, valid)
        s = self.steps[None, None]
        return {k: proj(s, h, valid)[0, 0].exp().mean(0) for k, proj in heads.items()}

    @torch.inference_mode()
    def match(self, heads, image, trail):
        if image.size != trail.size or ink.visual_hash(image) != trail.rgb:
            raise ValueError("The source pixels have changed")
        if (
            self.steps.shape[0] != len(trail.weights)
            or self.page.shape[0] != trail.weights.shape[1]
        ):
            raise ValueError("The observed grids differ")
        maps = self.maps(heads)
        if self.steps.shape[0] < 2:
            return maps
        return {
            name: v.Quote.make(image, matrix.reshape(trail.grid).cpu().numpy())
            for name, matrix in maps.items()
        }


class Trace:
    """Read-only hooks on the ordinary page path, including live-layer replay."""

    def __init__(self):
        self.states = []
        self.prefill = None
        self.ids = None

    def observe_ids(self, layer, args, kwargs):
        if self.ids is None:
            ids = kwargs["input_ids"]
            if ids.ndim != 2 or ids.shape[0] != 1:
                raise ValueError("Observe one unpadded request")
            self.ids = ids[0].detach().clone()

    def observe_page(self, layer, args):
        if self.prefill is None:
            x = args[0]
            if (
                x.ndim != 3
                or x.shape[0] != 1
                or self.ids is None
                or x.shape[1] != len(self.ids)
            ):
                raise ValueError("The page needs a complete first request")
            self.prefill = x[0].detach()

    def observe_step(self, layer, args):
        x = args[0]
        if (
            x.ndim != 3
            or x.shape[0] != 1
            or self.ids is None
            or x.shape[1] != (1 if self.states else len(self.ids))
        ):
            raise ValueError("One state is needed for every decision")
        # The following live step can overwrite a CUDA replay buffer.
        self.states.append(x[0, -1].detach().clone())

    def collect(self, reply):
        trail = reply.trail
        if (
            self.ids is None
            or self.prefill is None
            or not self.states
            or trail is None
            or (
                len(self.states) != len(trail.weights)
                or len(self.ids) != reply.turn.result.prompt_positions
            )
        ):
            raise ValueError("Missing prompt, source or answer steps")
        a, b = eye.span(self.ids.cpu().tolist(), trail.weights.shape[1])
        return States(self.prefill[a:b].clone(), torch.stack(self.states))

    @contextmanager
    def listen(self, trunk):
        if self.ids is not None or self.prefill is not None or self.states:
            raise ValueError("Use a fresh trace for each request")
        layers = trunk.language_model.layers
        hooks = []
        try:
            hooks.append(
                trunk.register_forward_pre_hook(self.observe_ids, with_kwargs=True)
            )
            hooks.append(
                layers[eye.SOURCE].register_forward_pre_hook(
                    self.observe_page, prepend=True
                )
            )
            hooks.append(
                layers[eye.LOOK].register_forward_pre_hook(
                    self.observe_step, prepend=True
                )
            )
            yield self
        finally:
            for h in hooks:
                h.remove()


@torch.inference_mode()
def read(reader, heads, *parts, page, **options):
    """Return an ordinary reply plus a suggested source cut, if any, per head."""
    if not heads or page is None or not hasattr(reader.model, "update"):
        raise ValueError(
            "Use the page reader, an attached page and at least one alignment model"
        )
    with reader.model.lock:
        with Trace().listen(reader.model.trunk) as trace:
            result = reader.read(*parts, page=page, **options)
        observed = trace.collect(result)
        quotes = observed.match(heads, result.turn.page.picture(), result.trail)
    return result, quotes
