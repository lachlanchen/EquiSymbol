"""A fixed quotation and a learned decision to show it, with shared visual work."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
import json
import math

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn

from .geometry_system import System
from .phrase_execution import Execution, layout
from .phrase_reader import D, INTERVAL, LOCAL, Field, Block
from .phrase_system import load_part, verified

ROOT = Path(__file__).resolve().parents[1]
DEEP = ROOT / ".local/stream-v1/evidence-geometry/deep/model.json"
READER = "c448686f53912fba9a4672d86f43682892e2b82bf1221d10c4c0c3e84cdb7bc3"
OUTCOMES = ("hit", "miss", "absent")
SPLIT = 4
STAGES = 12


class Observation(NamedTuple):
    # All locations use physical mark units, before phrase grouping.
    site: torch.Tensor
    log_mass: torch.Tensor
    early: torch.Tensor
    keep: torch.Tensor
    focus: torch.Tensor
    query: torch.Tensor


def regions(field: Field, owner, site):
    """At the resolution of runs, keep exact multiplicities for pooling."""
    j = torch.arange(owner.size(1), device=owner.device)[None, :]
    a = (site // INTERVAL).view(-1, 1)
    b = a + (site % INTERVAL).view(-1, 1) + 1

    def group(mark):
        return torch.zeros_like(field.words, dtype=torch.float32).scatter_add_(
            1, owner, mark.float()
        )

    return group((a <= j) & (j < b)), group(j < field.sizes[:, :1])


@torch.no_grad()
def locate(reader, field: Field):
    """Split the original learned path without adding a second camera."""
    if reader.training or len(reader.layers) != STAGES or reader.extra:
        raise ValueError("Expected a frozen twelve-block reader")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=field.words.is_cuda):
        owner, valid, cells = reader.features(field)
        words = field.words.long()
        total = torch.zeros(
            (*words.shape, LOCAL), device=words.device, dtype=torch.float32
        )
        total.scatter_add_(1, owner[..., None].expand_as(cells), cells.float())
        time = torch.arange(words.shape[1], device=words.device).clamp_max(511)
        x = reader.start(
            reader.book(words) + reader.sequence[time] + reader.fuse(total)
        )
        x = reader.dropout(x)
        keep = (words != 1)[:, None, None, :]
        for k, layer in enumerate(reader.layers):
            x = layer(x, keep)
            if k + 1 == SPLIT:
                early = x
        score = reader.pick(field, x, cells, owner, valid)
    pick = score.argmax(dim=1, keepdim=True)
    log_mass = score.gather(1, pick) - score.logsumexp(1, keepdim=True)
    focus, question = regions(field, owner, pick)
    return Observation(pick[:, 0], log_mass, early, keep, focus, question)


def mean_by_mark(x, row):
    return (x.float() * row[..., None]).sum(1) / row.sum(1, keepdim=True).clamp_min(1)


class Decision(nn.Module):
    """Attend to an occurrence, with no proposed character or answer string input."""

    def __init__(self):
        super().__init__()
        self.tail = nn.ModuleList(Block() for _ in range(STAGES - SPLIT))
        self.mark = nn.Parameter(torch.empty(D))
        nn.init.normal_(self.mark, std=0.05)
        self.readout = nn.Sequential(
            nn.Linear(3 * D + 1, D),
            nn.GELU(),
            nn.LayerNorm(D),
            nn.Dropout(0.1),
            nn.Linear(D, 3),
        )
        nn.init.normal_(self.readout[-1].weight, std=0.01)
        nn.init.zeros_(self.readout[-1].bias)

    def initialize(self, reader):
        if reader.training or len(reader.layers) != STAGES or reader.extra:
            raise ValueError("Twelve frozen blocks required")
        for a, b in zip(self.tail, reader.layers[SPLIT:], strict=True):
            a.load_state_dict(b.state_dict())
        return self

    def forward(self, view: Observation):
        x = view.early + (view.focus > 0)[..., None] * self.mark
        for layer in self.tail:
            x = layer(x, view.keep)
        # Put the small classifier in fp32 even when attention uses bf16.
        with torch.autocast("cuda", enabled=False):
            row = torch.cat(
                (
                    x[:, 0].float(),
                    mean_by_mark(x, view.query),
                    mean_by_mark(x, view.focus),
                    view.log_mass.float(),
                ),
                1,
            )
            return self.readout(row)


def odds(logits):
    hit, miss, absent = logits.float().unbind(-1)
    return hit - absent, torch.logaddexp(hit, miss) - absent


def threshold(values, truth, languages):
    """Hit-only lower quantiles. A null threshold means accept every proposal."""
    scores = np.asarray(values, dtype=np.float64)
    hit = np.asarray(truth) == 0
    lang = np.asarray(languages)
    if not (
        hit.shape == lang.shape == scores.shape
        and scores.ndim == 1
        and np.isfinite(scores).all()
        and set(lang.tolist()) == {0, 1}
    ):
        raise ValueError("Require finite, aligned calibration scores")
    stats = {}
    for k, name in enumerate(("en", "zh")):
        x = scores[hit & (lang == k)]
        n = len(x)
        rank = (8 * (n + 1)) // 100
        cut = float(np.partition(x, rank - 1)[rank - 1]) if rank else None
        below = 0 if cut is None else int((x < cut).sum())
        assert below < max(rank, 1)
        stats[name] = dict(n=n, rank=rank, below=below, cut=cut)
    cuts = [v["cut"] for v in stats.values()]
    return dict(threshold=min(cuts) if None not in cuts else None, groups=stats)


def publish(value, cut):
    if not (math.isfinite(value) and (cut is None or math.isfinite(cut))):
        raise ArithmeticError("Nonfinite decision")
    return cut is None or value >= cut


class SelectiveExecution(Execution):
    """A serial call consumes only its own scores. Captures keep stable auxiliary storage."""

    def __init__(self, net, lexicon, heads, *, capture=False):
        self.heads = dict(heads)
        if not self.heads or any(
            x.training or any(p.requires_grad for p in x.parameters())
            for x in self.heads.values()
        ):
            raise ValueError("Use frozen decisions")
        self.eager = None
        self.saved = {}
        self.latest = None
        super().__init__(net, lexicon, capture=capture)
        self.bytes += sum(t.numel() * t.element_size() for t in self.saved.values())

    def _read(self, field):
        view = locate(self.net, field)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=field.words.is_cuda):
            self.eager = torch.stack(
                [torch.stack(odds(m(view)), dim=-1) for m in self.heads.values()], 1
            )
        return torch.stack([view.site.float(), view.log_mass[:, 0].exp()], 1).flatten()

    def _record(self, t, p, lane):
        replay = super()._record(t, p, lane)
        self.saved[t, p] = self.eager
        return replay

    @torch.inference_mode()
    def __call__(self, *args):
        self.latest = None
        result = super().__call__(*args)
        raw = self.saved[layout(*self.last_layout)] if self.buffers else self.eager
        values = {}
        for mode, (h, p) in zip(self.heads, raw[0].tolist(), strict=True):
            if not (math.isfinite(h) and math.isfinite(p)):
                raise ArithmeticError("Invalid scores")
            values[mode] = h
            values[mode + "_presence"] = p
        self.latest = values
        return result

    def take(self):
        out, self.latest = self.latest, None
        if out is None:
            raise RuntimeError("A successful call is required")
        return out


@dataclass(frozen=True)
class Verdict:
    # A diagnostic interface keeps the underlying proposal separate from any released answer.
    proposal: object
    accepted: bool
    score: float
    cutoff: float | None

    @property
    def answer(self):
        return self.proposal if self.accepted else None


def restore(path, sha, device="cpu"):
    state = load_file(str(verified(path, sha)))
    return load_part(Decision(), state).to(device)


class Reader:
    """One image or editable glyph stream and one question per call."""

    def __init__(self, model, decision, cutoff, *, capture=False):
        self.model = model
        self.cutoff = cutoff
        self.execution = SelectiveExecution(
            model.reader, model.attention.lexicon, {"reader": decision}, capture=capture
        )
        self.model.attention = self.execution

    @classmethod
    def load(cls, release, checksum, *, manifest=DEEP, device="cpu", capture=False):
        meta = json.loads(verified(release, checksum).read_bytes())
        if meta["reader"] != READER:
            raise ValueError("Wrong base for decision")
        model = System.load(manifest, READER, device=device, capture=False)
        decision = restore(
            Path(release).parent / "separated.safetensors", meta["weights"], device
        )
        return cls(
            model, decision, meta["rules"]["separated"]["threshold"], capture=capture
        )

    @torch.inference_mode()
    def read(self, question, source):
        proposal = self.model.read(question, source)
        score = self.execution.take()["reader"]
        return Verdict(proposal, publish(score, self.cutoff), score, self.cutoff)
