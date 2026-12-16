"""Recover ink under an invariant visual question reader.

Activation gains belong only to measurement() for drawing. Ordinary
queries still use the unmodified encoder via ContextReader.states().
The model owns one copy of each recurrent block and one output canvas.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from safetensors.torch import load
import torch
from torch import nn
import torch.nn.functional as F

from radial.stream_visual_encoder import rotate, pick
from .context_reader import ContextReader, Reader, STEPS, STRIDE, PARAMETERS


GAINS = 9472
ROUTES = ("canvas", "recall")


def recalled(block, state, angles, gains):
    """Multiply keys before rotation. A block can have more than one visit."""
    b, t, d = state.shape
    q, k, v = block.qkv(block.first(state)).chunk(3, -1)
    dk, dv, df = gains.to(q.dtype).split((d, d, block.contract.in_features))
    shape = (b, t, block.heads, d // block.heads)
    cs = angles.to(q.dtype)
    mix = F.scaled_dot_product_attention(
        rotate(q.reshape(shape), cs).transpose(1, 2),
        rotate((k * dk).reshape(shape), cs).transpose(1, 2),
        (v * dv).reshape(shape).transpose(1, 2),
        is_causal=False,
    )
    state = state + block.mix(mix.transpose(1, 2).reshape(b, t, d))
    gate, value = block.gate(block.second(state)).chunk(2, -1)
    return state + block.contract((F.silu(gate) * value) * df)


class RecalledReader(ContextReader):
    def __init__(self, route: str):
        super().__init__()
        if route not in ROUTES:
            raise ValueError("Require canvas or recall")
        self.route = route
        self.gains = nn.Parameter(torch.ones(4, 2368)) if route == "recall" else None
        extra = GAINS if route == "recall" else 0
        if self.size() != PARAMETERS + extra:
            raise ArithmeticError("Unexpected budget")

    @classmethod
    def start(cls, source, route):
        if (
            type(source) is not ContextReader
            or source.training
            or any(p.requires_grad for p in source.parameters())
        ):
            raise ValueError("Start from the frozen shared context")
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            ready = cls(route)
            state = source.state_dict()
            if ready.gains is not None:
                state["gains"] = ready.gains.detach()
            ready.load_state_dict(state, strict=True)
            ready.to(next(source.parameters()).device).eval().requires_grad_(False)
        return ready

    def adapt(self):
        self.eval().requires_grad_(False)
        self.canvas.requires_grad_(True)
        if self.gains is not None:
            self.gains.requires_grad_(True)
        return self

    def measurement(self, inputs, roles, sites):
        if self.gains is None:
            return super().measurement(inputs, roles, sites)
        enc = self.encoder
        x = enc.images(inputs, roles)
        b, t, _ = x.shape
        if not t or t % STRIDE or t > enc.cfg.groups * STRIDE:
            raise ValueError("Wrong number of cells")
        h = x.reshape(b, t // STRIDE, -1)
        cs = enc.angle[:, :, : h.shape[1]]
        for j in STEPS:
            h = recalled(enc.layers[j], h, cs, self.gains[j])
        y = enc.separate(enc.finish(h)).reshape(b, t, -1)
        return pick(enc.out(y + enc.skip(x)), sites)

    def extras(self):
        return {k: v for k, v in self.state_dict().items() if k == "gains" or k.startswith("canvas.")}

    def inventory(self):
        info = super().inventory()
        extra = GAINS if self.gains is not None else 0
        info["selection"] -= extra
        info["gains"] = extra
        return info


def restore(source: Reader, path, *, route: str, parent: str, checksum: str):
    """Load the drawing parameters on top of the exact original reader.

    The returned model owns its head and keeps the shared optical camera.
    The replacement file cannot alter an upstream lookup or a spelling row.
    """
    data = Path(path).read_bytes()
    if source.arm != "shared" or parent != source.fit or not parent:
        raise ValueError("Mismatched reader")
    if sha256(data).hexdigest() != checksum:
        raise ValueError("Wrong drawing checkpoint")
    delta = load(data)
    layer = RecalledReader.start(source.layer, route)
    refs = layer.extras()
    if delta.keys() != refs.keys():
        raise ValueError("Extra or missing drawing weight")
    for k, t in delta.items():
        if t.shape != refs[k].shape or t.dtype != refs[k].dtype or not torch.isfinite(t).all():
            raise ValueError("Invalid drawing weight " + k)
    state = layer.state_dict()
    state.update(delta)
    layer.load_state_dict(state, strict=True)
    out = Reader(layer, source.eye, source.arm, parent)
    out.drawing_sha256 = checksum
    return out
