"""Change normalisation gains in an exclusively held 8B reader.

During fitting, every use of a normalisation recomputes the constrained
gains. In service the ordinary forward graph sees the final stored vectors.
"""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils import parametrize

START = 26
BLOCKS = 10
WIDTH = 4096
NAMES = ("input_layernorm", "post_attention_layernorm")
COUNT = WIDTH * BLOCKS * len(NAMES)
FILE = Path("models/glyph-stream/reading-gain/weights.safetensors")


def address():
    for i in range(START, START + BLOCKS):
        for name in NAMES:
            yield str(i) + "_" + name, i, name


def layers(model):
    stack = model.language_model.layers
    if len(stack) != START + BLOCKS:
        raise ValueError("Expected a stock 36-block text decoder")
    out = {}
    for key, i, name in address():
        x = getattr(stack[i], name)
        if (
            parametrize.is_parametrized(x)
            or x.weight.requires_grad
            or x.weight.dtype != torch.bfloat16
            or x.weight.shape != (WIDTH,)
        ):
            raise ValueError("Need an unmodified frozen bfloat16 gain")
        out[key] = x
    if len({x.weight.data_ptr() for x in out.values()}) != len(out):
        raise ValueError("Shared or unavailable gain vector")
    return out


def stacked(tensors):
    return torch.stack([tensors[k] for k, _, _ in address()])


def snapshot(model):
    return {key: m.weight.detach().clone() for key, m in layers(model).items()}


def identity(values):
    raw = (
        stacked(values).detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    )
    return sha256(raw).hexdigest()


def valid(values):
    if set(values) != {k for k, _, _ in address()} or any(
        v.shape != (WIDTH,) or v.dtype != torch.bfloat16 or v.requires_grad
        for v in values.values()
    ):
        raise ValueError("Invalid gain state")
    block = stacked(values).float()
    norm = block.square().sum(-1)
    if not bool((torch.isfinite(norm) & (norm > 0)).all()):
        raise ValueError("Nonfinite or empty gain")


def read(file=FILE, *, digest):
    from safetensors.torch import load

    raw = Path(file).read_bytes()
    if not digest or sha256(raw).hexdigest() != digest:
        raise ValueError("Changed reader update")
    state = load(raw)
    valid(state)
    return state


@contextmanager
def install(model, state, *, origin):
    """Swap the twenty vectors once for a whole session. Restore on any exit."""
    modules = layers(model)
    valid(state)
    previous = {k: v.weight for k, v in modules.items()}
    if not origin or identity(previous) != origin:
        raise ValueError("Different base or another update is active")
    fitted = {
        k: nn.Parameter(state[k].to(v.device, copy=True), requires_grad=False)
        for k, v in previous.items()
    }
    try:
        for k, module in modules.items():
            module.weight = fitted[k]
        yield
    finally:
        for k, module in modules.items():
            module.weight = previous[k]


def rescale(g, z):
    if g.ndim != 1 or z.shape != g.shape:
        raise ValueError("Expected a gain vector and its drive")
    u = (10 * z).tanh()
    power = g.square()
    centre = (power * u).sum() / power.sum()
    return g * (1 + 0.1 * (u - centre))


class Drive(nn.Module):
    def __init__(self):
        super().__init__()
        self.z = nn.Parameter(torch.zeros(WIDTH, dtype=torch.float32))

    def forward(self, base):
        return rescale(base.float(), self.z).to(base.dtype)


class Gain(nn.Module):
    def __init__(self):
        super().__init__()
        self.drive = nn.ModuleDict({k: Drive() for k, _, _ in address()})
        self.in_use = False

    @contextmanager
    def apply_to(self, model):
        if self.in_use:
            raise RuntimeError("Use only on an exclusively held model")
        modules = layers(model)
        attached = []
        self.in_use = True
        try:
            for key, module in modules.items():
                parametrize.register_parametrization(module, "weight", self.drive[key])
                attached.append(module)
            yield
        finally:
            for module in reversed(attached):
                parametrize.remove_parametrizations(
                    module, "weight", leave_parametrized=False
                )
            self.in_use = False

    @torch.no_grad()
    def freeze(self, model):
        base = snapshot(model)
        valid(base)
        final = {k: self.drive[k](g).contiguous() for k, g in base.items()}
        valid(final)
        return final
