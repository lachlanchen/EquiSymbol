"""Put learned information into the visual values of a frozen reader.

The two projections only see actual visual positions. The correction can be
spatially centred per image. Every subsequent decision uses the native KV cache.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from math import sqrt

import torch
from torch import nn
import torch.nn.functional as F

from .prompt import IMAGE_ID

ROOT = Path("models/glyph-stream/visual-values")
ARMS = ("level", "detail")
WIDTH, RANK, OUT, BLOCKS = 4096, 128, 1024, 10
COUNT = (WIDTH + OUT) * RANK * BLOCKS


@dataclass(frozen=True)
class Layout:
    rows: int
    width: int
    lengths: tuple[int, ...]
    index: torch.Tensor

    @classmethod
    def from_rows(cls, ids, width, device, *, expected=None):
        """Select row-major coordinates without peeking at any output tokens."""
        lengths = []
        ix = []
        for number, row in enumerate(ids):
            if not 0 < len(row) <= width:
                raise ValueError("Missing row or prompt truncation")
            start = len(ix)
            visual = False
            for j, token in enumerate(row):
                if token == IMAGE_ID:
                    if not visual:
                        lengths.append(0)
                    lengths[-1] += 1
                    ix.append(number * width + j)
                    visual = True
                else:
                    visual = False
            if expected is not None and len(ix) - start != expected[number]:
                raise ValueError("Image positions disagree with the visual encoder")
        if not ids or width <= 0:
            raise ValueError("Empty prompt")
        return cls(
            len(ids),
            width,
            tuple(lengths),
            torch.tensor(ix, device=device, dtype=torch.long),
        )

    def take(self, x):
        if x.ndim != 3 or x.shape[:2] != (self.rows, self.width):
            raise ValueError("The memory layout changed")
        return x.flatten(0, 1).index_select(0, self.index)

    def put(self, y, patch):
        return y.flatten(0, 1).index_copy(0, self.index, patch).reshape_as(y)


class Values(nn.Module):
    def __init__(self, arm, *, rank=RANK, width=WIDTH, out=OUT):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unregistered value field")
        self.arm = arm
        self.A = nn.Parameter(torch.empty(rank, width, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=sqrt(5))

    def forward(self, x, y, layout, observer=None):
        if not layout.lengths:
            return y
        visible = layout.take(x).float()
        original = layout.take(y)
        a = F.linear(visible, self.A)
        if self.arm == "detail":
            a = torch.cat(
                [z - z.mean(0, keepdim=True) for z in a.split(layout.lengths, dim=0)], 0
            )
        change = F.linear(a, self.B)
        written = (original.float() + change).to(y.dtype)
        if observer:
            observer(visible, original, change, written)
        return layout.put(y, written)


class Memory(nn.Module):
    def __init__(self, arm, *, blocks=BLOCKS, rank=RANK, width=WIDTH, out=OUT):
        super().__init__()
        self.arm = arm
        self.transforms = nn.ModuleList(
            Values(arm, rank=rank, width=width, out=out) for _ in range(blocks)
        )
        self.busy = False

    @contextmanager
    def inject(self, trunk, layout, observer=None):
        """Bound a single input computation. Training uses this at the cached cut."""
        if self.busy:
            raise RuntimeError("Reader is busy")
        stack = trunk.language_model.layers
        begin = len(stack) - len(self.transforms)
        if begin < 0:
            raise ValueError("Wrong reader depth")
        self.busy = True
        counts = [0] * len(self.transforms)

        def install(j, t):
            def add(module, args, y):
                counts[j] += 1

                def record(*values):
                    observer(j, layout, *values)

                return t(args[0], y, layout, record if observer else None)

            return add

        try:
            with ExitStack() as ctx:
                if layout.lengths:
                    for j, t in enumerate(self.transforms):
                        layer = stack[begin + j].self_attn.v_proj
                        if layer._forward_hooks:
                            raise ValueError(
                                "The value projection was already modified"
                            )
                        ctx.callback(layer.register_forward_hook(install(j, t)).remove)
                yield
            if any(k != int(bool(layout.lengths)) for k in counts):
                raise RuntimeError("Broken visual pass")
        finally:
            self.busy = False

    @contextmanager
    def apply_to(self, trunk, *, trace=None):
        """Attach only to forward calls with real images. No decode projection."""
        if self.busy or any(p.requires_grad for p in self.parameters()):
            raise RuntimeError("Only use frozen visual weights for serving")
        active = []

        def enter(module, args, kwargs):
            if active:
                raise RuntimeError("Overlapping prompts")
            if kwargs.get("pixel_values") is None:
                return
            ids = kwargs.get("input_ids")
            if ids is None and args:
                ids = args[0]
            if ids is None or ids.ndim != 2:
                raise ValueError("Require source ids with the photographed request")
            loc = Layout.from_rows(ids.tolist(), ids.size(1), ids.device)
            grid = kwargs.get("image_grid_thw")
            if (
                grid is None
                or tuple(int(t * h * w) // 4 for t, h, w in grid.tolist())
                != loc.lengths
            ):
                raise ValueError("One independent run per encoder image required")
            if trace is not None:
                trace.append(
                    dict(rows=loc.rows, width=loc.width, lengths=list(loc.lengths))
                )
            context = self.inject(trunk, loc)
            context.__enter__()
            active.append(context)

        def leave(module, args, out):
            if active:
                mgr = active.pop()
                if out is None:
                    failure = RuntimeError("Reader did not complete")
                    mgr.__exit__(type(failure), failure, None)
                else:
                    mgr.__exit__(None, None, None)

        with ExitStack() as ctx:
            ctx.callback(
                trunk.register_forward_pre_hook(enter, with_kwargs=True).remove
            )
            ctx.callback(trunk.register_forward_hook(leave, always_call=True).remove)
            try:
                yield
            finally:
                if active:
                    leave(None, None, None)


def read(arm, digest, device="cpu", file=None):
    from safetensors.torch import load

    if arm not in ARMS or not digest:
        raise ValueError("An exact release digest is required")
    raw = Path(file or ROOT / (arm + ".safetensors")).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected visual memory")
    with torch.random.fork_rng(devices=[]):
        memory = Memory(arm)
    state = load(raw)
    if sum(p.numel() for p in state.values()) != COUNT or any(
        p.dtype != torch.float32 or not torch.isfinite(p).all() for p in state.values()
    ):
        raise ValueError("Invalid coefficients")
    memory.load_state_dict(state, strict=True)
    return memory.to(device).eval().requires_grad_(False)
