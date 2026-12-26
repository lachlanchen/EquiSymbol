"""Two matched orthogonal interventions in the frozen reading blocks.

Row-vector convention. Parameters are shared across both normalisations of
a decoder block. A session holds its hooks exclusively. No answer, task or
language information enters the choice of map.
"""

from contextlib import contextmanager, ExitStack
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from . import reading_gain as gain

ROOT = Path("models/glyph-stream/reading-rotation")
ARMS = ("plane", "tile")
SEED = 1200471
SITES, WIDTH = gain.BLOCKS, gain.WIDTH
TILE = 16
COUNT = 2 * SITES * WIDTH


def shape(arm):
    if arm == "plane":
        return SITES, 2, WIDTH
    if arm == "tile":
        return SITES, 4, WIDTH // TILE, TILE // 2
    raise ValueError(arm)


def check(arm, z):
    if z.dtype != torch.float32 or z.shape != shape(arm):
        raise ValueError("Expected a complete float32 rotation")
    healthy = torch.isfinite(z).all()
    if arm == "plane":
        healthy &= (z[:, 0].square().sum(-1) > 0).all()
    if not bool(healthy):
        raise ValueError("Nonfinite or degenerate axis")


def plane(z):
    """Return two thin factors. The update is x + (x @ left) @ right."""
    a, w = z.unbind(-2)
    u = a / torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    v = (w - u * (u * w).sum(-1, keepdim=True)) * (2**-0.5)
    s = v.square().sum(-1, keepdim=True)
    left = torch.stack((u, v), dim=-1)
    right = torch.stack((v - s * u, -(u + v)), dim=-2)
    return left, right * (2 / (1 + s)).unsqueeze(-1)


def tile(z):
    """Compile four sparse stages into 16 by 16 row maps, in stage order."""
    if z.shape[-3] != 4 or z.shape[-1] != TILE // 2:
        raise ValueError("Wrong number of stages or pairs")
    # A row of the identity experiences the same rotations as a reader state.
    m = torch.eye(TILE, dtype=z.dtype, device=z.device).expand(
        *z.shape[:-3], z.shape[-2], TILE, TILE
    )
    h = z * 0.5
    h2 = h.square()
    inv = 1 / (1 + h2)
    cos = (1 - h2) * inv
    sin = (2 * h) * inv
    for b, (c, s) in enumerate(zip(cos.unbind(-3), sin.unbind(-3), strict=True)):
        d = 1 << b
        group = TILE // (2 * d)
        layout = (*s.shape[:-1], 1, group, d)
        low, high = m.reshape(*m.shape[:-1], group, 2, d).unbind(-2)
        c, s = c.reshape(layout), s.reshape(layout)
        m = torch.stack((low * c - high * s, low * s + high * c), -2).reshape(m.shape)
    return (m,)


def factors(arm, z):
    check(arm, z)
    return plane(z) if arm == "plane" else tile(z)


def change(x, maps):
    shape_in = x.shape
    y = x.reshape(-1, shape_in[-1]).to(maps[0].dtype)
    if len(maps) == 2:
        left, right = maps
        y = torch.addmm(y, y @ left, right)
    elif len(maps) == 1:
        (blocks,) = maps
        t = y.reshape(len(y), -1, TILE).transpose(0, 1)
        y = torch.bmm(t, blocks).transpose(0, 1)
    else:
        raise ValueError("Unknown rotation layout")
    return y.reshape(shape_in).to(x.dtype)


class Rotation(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        z = torch.zeros(shape(arm), dtype=torch.float32)
        if arm == "plane":
            gen = torch.Generator(device="cpu").manual_seed(SEED)
            z[:, 0] = torch.randn(SITES, WIDTH, generator=gen, dtype=z.dtype) / 64
        self.vectors = nn.Parameter(z)
        self.in_use = False

    @contextmanager
    def apply_to(self, model, *, accumulate=False, observe=None):
        """Use throughout one inference session or one full optimiser update.

        Accumulation gives each microbatch its own graph for the states. The
        small map compiler is differentiated only once per complete update.
        """
        if self.in_use:
            raise RuntimeError("Concurrent use of a rotation")
        layers = gain.layers(model)
        if any(m._forward_hooks for m in layers.values()):
            raise RuntimeError("An intervention is already active")
        if any(m.weight.device != self.vectors.device for m in layers.values()):
            raise ValueError("All reading blocks must be on the rotation device")
        if accumulate and (
            not torch.is_grad_enabled() or not self.vectors.requires_grad
        ):
            raise RuntimeError("Training session requires autograd")
        compiled = factors(self.arm, self.vectors)
        live = (
            tuple(t.detach().requires_grad_() for t in compiled)
            if accumulate
            else compiled
        )
        blocks = {
            i: tuple(x[i - gain.START] for x in live)
            for i in range(gain.START, gain.START + SITES)
        }

        def hook(i, key):
            def apply(_, inputs, output):
                y = change(output, blocks[i])
                if observe is not None:
                    observe(i - gain.START, key, output, y)
                return y

            return apply

        self.in_use = True
        try:
            with ExitStack() as finish:
                for key, i, _ in gain.address():
                    finish.callback(
                        layers[key].register_forward_hook(hook(i, key)).remove
                    )
                yield
            if accumulate:
                if any(m.grad is None for m in live):
                    raise RuntimeError("Empty update")
                torch.autograd.backward(compiled, tuple(m.grad for m in live))
        finally:
            self.in_use = False


def read(arm, *, digest, file=None):
    from safetensors.torch import load

    shape(arm)
    raw = Path(file or ROOT / (arm + ".safetensors")).read_bytes()
    if not digest or sha256(raw).hexdigest() != digest:
        raise ValueError("Different rotation weights")
    state = load(raw)
    if set(state) != {"vectors"}:
        raise ValueError("Unexpected state")
    check(arm, state["vectors"])
    r = Rotation(arm)
    r.load_state_dict(state, strict=True)
    return r.requires_grad_(False).eval()


@contextmanager
def install(model, rotation, *, origin):
    weights = gain.snapshot(model)
    if not origin or gain.identity(weights) != origin:
        raise ValueError("Another gain or unknown reader")
    if rotation.vectors.requires_grad:
        raise ValueError("A deployment must be frozen")
    with rotation.to(next(iter(weights.values())).device).apply_to(model):
        yield
