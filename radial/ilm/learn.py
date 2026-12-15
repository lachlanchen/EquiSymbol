"""Self-supervised prediction and optional answer learning on anonymous glyph streams.

The auxiliary target may have a different cell count, physical resolution,
script and grouping from the input. A small alignment table relates spans.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import save as tensors

from ..stream_glance import Selector
from ..stream_glance_reader import Reader
from ..stream_image_pointer import marginal
from ..stream_visual_quotation import blank_question
from .prediction import Predictor, blocks, masked_states, cosine
from .weights import unpack
from .views import Pair


@dataclass(frozen=True)
class Groups:
    """Flatten source cells in view order, reducing each contiguous group once."""

    position: torch.Tensor
    lengths: torch.Tensor
    opposite: torch.Tensor
    owners: torch.Tensor
    cells: torch.Tensor
    extents: torch.Tensor
    whole: torch.Tensor

    def mean(self, x):
        data = x.flatten(0, 1).index_select(0, self.position).float()
        return torch.segment_reduce(data, "mean", lengths=self.lengths)

    def mask(self, shape, *, rng=None, block=8):
        blockmask = blocks(self.extents, shape[1], False, generator=rng, block=block)
        sites = blockmask[self.owners, self.cells + 1]
        expanded = torch.repeat_interleave(sites, self.lengths, output_size=self.position.numel())
        hidden = expanded.new_zeros(shape)
        hidden.view(-1)[self.position] = expanded
        return hidden, sites


def grouping(pairs, width, device):
    positions = []
    lengths = []
    opposite = []
    owners = []
    units = []
    extents = []
    whole = []
    row = 0
    for example, item in enumerate(pairs):
        links = item.links
        left = len(owners)
        n = len(links)
        extents.append([1, n])
        for side, v in enumerate([item.first, item.other]):
            if v is None:
                continue
            q = len(v.question)
            if q + len(v.source) > width:
                raise ValueError("Short batch layout")
            start = row * width + q
            positions.extend(range(start, start + len(v.source)))
            last = 0
            for j, u in enumerate(links):
                end = u[side]
                lengths.append(end - last)
                owners.append(example)
                units.append(j)
                whole.append(v.blank)
                opposite.append(left + (n if side == 0 and item.other else 0) + j)
                last = end
            row += 1

    def long(v):
        return torch.tensor(v, device=device, dtype=torch.long)

    return Groups(
        long(positions),
        long(lengths),
        long(opposite),
        long(owners),
        long(units),
        long(extents),
        torch.tensor(whole, dtype=torch.bool, device=device),
    )


@dataclass(frozen=True)
class Batch:
    page: object
    bank: torch.Tensor
    groups: Groups
    labelled: torch.Tensor
    locations: torch.Tensor
    examples: int

    @classmethod
    def prepare(cls, reader, pairs):
        data = tuple(pairs)
        if not data or not all(isinstance(t, Pair) for t in data):
            raise ValueError("Supply at least one pair")
        views = [v for item in data for v in [item.first, item.other] if v is not None]
        observed = reader.observe([(v.question, v.source) for v in views])
        # Measurements are immutable inference tensors. Create autograd-compatible storage.
        frozen = observed.page
        page = type(frozen)(*(x.clone() if x is not None else None for x in frozen))
        bank = observed.bank.clone()
        device = bank.device
        rows = []
        targets = []
        for i, v in enumerate(views):
            if v.answers:
                rows.append(i)
                targets.append(
                    torch.tensor(
                        [(len(v.question) + left) * 96 + right - left - 1 for left, right in v.answers],
                        device=device,
                        dtype=torch.long,
                    )
                )
        group = grouping(data, page[0].shape[1], device)
        labels = torch.tensor(rows, dtype=torch.long, device=device)
        locations = (
            pad_sequence(targets, batch_first=True, padding_value=-1) if rows else labels.view(0, 1)
        )
        return cls(page, bank, group, labels, locations, len(data))


def loss(model, batch, *, kind="effect", coefficient=2.0, rng=None, block=8):
    """Auxiliary losses weight each hidden correspondence group once per view.

    A page with no prompt always predicts whole representations. Explicit source
    coordinates affect the supervised likelihood only. They never select masks.
    """
    if (
        kind not in ("effect", "whole", "same", "detached")
        or not isfinite(coefficient)
        or coefficient < 0
    ):
        raise ValueError("Unknown learning rule")
    if not len(batch.labelled) and (kind == "detached" or not coefficient):
        raise ValueError("No backbone signal in this batch")
    x, bank, group = batch.page, batch.bank, batch.groups
    zero = bank.new_zeros(())
    nll = correct = extra = count = zero
    if len(batch.labelled):
        logits = model.reader(x, bank).index_select(0, batch.labelled)
        nll = marginal(logits, batch.locations).mean()
        correct = (logits.detach().argmax(-1, keepdim=True) == batch.locations).any(1).sum()
    if coefficient:
        hidden, chosen = group.mask(x[0].shape, rng=rng, block=block)
        with torch.no_grad():
            target = model.target.states(x, bank).float()
            if kind != "whole":
                d = target - model.target.states(blank_question(x), bank).float()
                target = torch.where(group.whole[:, None], group.mean(target), group.mean(d))
            else:
                target = group.mean(target)
            if kind != "same":
                target = target.index_select(0, group.opposite)
        z = masked_states(model.reader, x, bank, hidden)
        if kind == "detached":
            z = z.detach()
        predicted = group.mean(model.head(z))
        count = chosen.sum()
        extra = (1 - cosine(predicted, target)).masked_fill(~chosen, 0).sum() / count
    return nll + coefficient * extra, dict(
        answers=len(batch.labelled),
        examples=batch.examples,
        correct=correct.detach(),
        nll=nll.detach(),
        hidden=count.detach(),
        prediction=extra.detach(),
    )


def model(edition="together", *, device="cpu", seed=1):
    """Start with random weights or the exact serving coordinates of any public reader."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        base = Selector("shift")
        if edition != "scratch":
            data = unpack({k: x.detach().numpy() for k, x in base.state_dict().items()}, edition)
            base.load_state_dict({k: torch.from_numpy(x) for k, x in data.items()}, strict=True)
        return Predictor(base).to(device)


class Learner:
    """Use prepare once per batch. step updates the same encoder used by the page reader."""

    def __init__(self, net, *, rate=1e-4, seed=42, decay=0.996):
        if not 0 < rate <= 1 or not 0 <= decay < 1:
            raise ValueError("Invalid schedule")
        self.net = net.train()
        self.decay = decay
        self.sensor = Reader(net.target)
        self.device = self.sensor.device
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.optimizer = torch.optim.AdamW(
            list(net.reader.parameters()) + list(net.head.parameters()), lr=rate, weight_decay=0.01
        )
        self.steps = 0

    def prepare(self, pairs):
        return Batch.prepare(self.sensor, pairs)

    def step(self, batch, **policy):
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            joint, stats = loss(self.net, batch, rng=self.rng, **policy)
        if not torch.isfinite(joint):
            raise FloatingPointError("Nonfinite objective")
        joint.backward()
        norms = [
            torch.nn.utils.clip_grad_norm_(a.parameters(), 1.0, error_if_nonfinite=True)
            for a in (self.net.reader, self.net.head)
        ]
        self.optimizer.step()
        self.net.advance(self.decay)
        self.steps += 1
        return dict(
            step=self.steps,
            **{
                k: int(v) if k in ("examples", "answers", "correct", "hidden") else float(v)
                for k, v in stats.items()
            },
            loss=float(joint.detach()),
            reader_grad=float(norms[0]),
            head_grad=float(norms[1]),
        )

    def export(self, *, prediction=False):
        """No optimizer state, teacher, or training records are required to run these bytes."""
        data = {k: v.detach().cpu().contiguous() for k, v in self.net.reader.state_dict().items()}
        if prediction:
            data.update(
                {
                    "predict." + k: v.detach().cpu().contiguous()
                    for k, v in self.net.head.state_dict().items()
                }
            )
        return tensors(data)
