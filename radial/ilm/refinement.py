"""A second visual emission at DRAW slots, without a second autoregressive pass.

A draft commits the planning trajectory. The projected stream can only
replace a drawing by one original source cell. All coordinates are local
to the unmodified pictured prompt, including controls.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from hashlib import sha256
from math import sqrt
from pathlib import Path

from safetensors.torch import load, save
import torch
from torch.nn import functional as F

from .. import stream_visible_steps as sampling, stream_visible_reply as action
from ..stream_written_page import Answer

DENSE = 128
WIDTH = 384
KEY = 256


def checked(file, pin):
    f = Path(file)
    if not f.is_file() or not 1 <= f.stat().st_size <= 2**21:
        raise ValueError("Expected a compact output head")
    raw = f.read_bytes()
    if not pin or sha256(raw).hexdigest() != pin:
        raise ValueError("Wrong emission weights")
    return load(raw)


@dataclass(frozen=True)
class Refinement:
    """Four factors. The only discrete address is over the caller's visible source."""

    gate: torch.Tensor
    offset: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor

    def __post_init__(self):
        n = self.left.shape[0] if self.left.ndim == 2 else -1
        if (
            not 1 <= n <= DENSE
            or self.gate.shape != (1, WIDTH)
            or self.offset.shape != (1,)
            or self.left.shape != (n, WIDTH)
            or self.right.shape != (n, KEY)
            or any(
                v.device != self.left.device
                or v.dtype != torch.float32
                or v.requires_grad
                or not torch.isfinite(v).all()
                for v in self.arrays().values()
            )
        ):
            raise ValueError("Expected a finite head for the 54.75M writer")

    @property
    def rank(self):
        return self.left.size(0)

    def arrays(self):
        return dict(gate=self.gate, offset=self.offset, left=self.left, right=self.right)

    @property
    def count(self):
        return sum(v.numel() for v in self.arrays().values())

    @classmethod
    def extract(cls, file, pin):
        v = checked(file, pin)

        def subtract(x):
            return (x[action.LIFT] - x[action.DRAW]).unsqueeze(0)

        if v["slots.weight"].shape != (2 * DENSE, KEY) or v["start.weight"].size(0) != DENSE:
            raise ValueError("Unexpected address dimensions")
        return cls(
            subtract(v["choose.weight"]),
            subtract(v["choose.bias"]),
            v["start.weight"].clone(),
            v["slots.weight"][:DENSE].clone(),
        )

    def compress(self, rank=4):
        if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank < self.rank:
            raise ValueError("Choose a smaller rank")
        a = self.left.cpu().double().T @ self.right.cpu().double()
        u, d, vh = torch.linalg.svd(a, full_matrices=False)
        root = d[:rank, None].sqrt()
        x = (root * u.T[:rank]).float().contiguous()
        y = (root * vh[:rank]).float().contiguous()
        residual = a - x.double().T @ y.double()
        return Refinement(self.gate.cpu(), self.offset.cpu(), x, y), dict(
            rank=rank,
            sigma_max=float(d[0]),
            sigma_next=float(d[rank]),
            retained_square=float(d[:rank].square().sum() / d.square().sum().clamp_min(1e-256)),
            spectral_error=float(torch.linalg.matrix_norm(residual, ord=2)),
        )

    def export(self):
        return save({k: v.cpu().contiguous() for k, v in self.arrays().items()})

    def to(self, device):
        return Refinement(**{k: v.to(device) for k, v in self.arrays().items()})

    @classmethod
    def load(cls, file, pin, device="cpu"):
        values = checked(file, pin)
        if set(values) != {"gate", "offset", "left", "right"}:
            raise ValueError("Unknown emission schema")
        return cls(**values).to(device)

    def logits(self, state, source):
        return (
            F.linear(state, self.gate, self.offset).squeeze(-1),
            F.linear(state, self.left) @ F.linear(source, self.right).transpose(1, 2) / sqrt(DENSE),
        )

    @torch.inference_mode()
    def emit(self, drafts, state, source, cells):
        """Ties stay DRAW at the gate and use the first address in the softmax.

        The added log probabilities follow the two conditional decisions
        given the draft. Sum over aliases to measure a visible string.
        """
        b, t, d = state.shape
        s = source.size(1)
        if (
            len(drafts) != b
            or not t
            or not s
            or d != WIDTH
            or cells.dtype != torch.bool
            or source.shape != (b, s, KEY)
            or cells.shape != (b, s)
            or s > 4096
            or any(len(x.events) > t for x in drafts)
        ):
            raise ValueError("Incompatible draft or clock")
        rows = []
        usable = cells.any(1, keepdim=True)
        safe = cells | ~usable
        chunk = max(1, (2**22) // (b * s))
        for at in range(0, t, chunk):
            gate, score = self.logits(state[:, at : at + chunk].float(), source.float())
            pick = (gate > 0) & usable
            score = score.masked_fill(~safe[:, None, :], -torch.inf)
            best, pos = score.max(dim=2)
            tied = (score == best[:, :, None]).sum(2)
            weight = torch.log_softmax(score.double(), dim=2).gather(2, pos[:, :, None]).squeeze(2)
            logp = torch.where(usable, F.logsigmoid(gate.double().abs()), 0.0)
            values = torch.stack((pick, pos, tied, logp, weight), dim=2)
            torch._assert_async(
                (torch.isfinite(gate).all() & torch.isfinite(values).all()), "Bad layer scores"
            )
            rows.append(values)
        choices = torch.cat(rows, dim=1).cpu().tolist()
        n = cells.sum(1).cpu().tolist()
        outputs = []
        for draft, decisions, width in zip(drafts, choices, n, strict=True):
            events = []
            for j, e in enumerate(draft.events):
                if e.verb == action.DRAW:
                    pick, pos, ties, cond, p = decisions[j]
                    if pick:
                        e = sampling.Event(
                            action.LIFT,
                            e.logp + cond,
                            None,
                            int(pos),
                            int(pos),
                            p,
                            width,
                            None,
                            int(ties),
                        )
                    elif width:
                        e = replace(e, logp=e.logp + cond)
                events.append(e)
            item = sampling.Emission(tuple(events), draft.stop)
            check(draft, item)
            outputs.append(item)
        return outputs


def check(draft, answer):
    """Inspect the action contract independently of the language or collection."""
    if draft.stop != answer.stop or len(draft.events) != len(answer.events) or draft.size != answer.size:
        raise ValueError("Changed output extent")
    selected = []
    for j, (a, b) in enumerate(zip(draft.events, answer.events, strict=True)):
        if a.verb != action.DRAW:
            if a != b:
                raise ValueError("Changed a planned copy or control")
        elif b.verb == action.LIFT and b.begin == b.end:
            selected.append(j)
        elif b.verb != action.DRAW or b.ink != a.ink:
            raise ValueError("A drawing may change only to one source cell")
    return tuple(selected)


class _Trace:
    """A per-call view, leaving the original network, cache and other calls untouched."""

    def __init__(self, model):
        self.model = model
        self.values = []

    def __getattr__(self, k):
        return getattr(self.model, k)

    def encode(self, *args):
        memory = self.model.encode(*args)
        self.source = memory.visible
        self.cells = memory.cells
        return memory

    def decode(self, *args, **kwargs):
        h, cache = self.model.decode(*args, **kwargs)
        self.values.append(h[:, -1:].clone())
        return h, cache


@dataclass(frozen=True)
class Drafts:
    original: list
    state: torch.Tensor
    source: torch.Tensor
    cells: torch.Tensor

    @classmethod
    @torch.inference_mode()
    def predict(cls, model, view, **options):
        probe = _Trace(model)
        runs = sampling.predict(probe, *view, **options)
        return cls(runs, torch.cat(probe.values, dim=1), probe.source, probe.cells)

    def render(self, pages, head=None):
        result = (
            self.original
            if head is None
            else head.emit(self.original, self.state, self.source, self.cells)
        )
        return [Answer.render(p, r) for p, r in zip(pages, result, strict=True)]
