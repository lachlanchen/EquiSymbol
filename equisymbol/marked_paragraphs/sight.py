"""Observe only the keys of the illustrations and two query vectors per head.

Calling this on a model never changes the attention mask, the hidden vectors,
the weights or the first writing logits. Run one request batch at a time.
"""

from dataclasses import dataclass
import math

import numpy as np
import torch

from equisymbol.following_ink.model import norm, rotate
from equisymbol.ink_translation.addresses import pixels
from equisymbol.open_quote import pages
from equisymbol.answer_runs.tape import CONTEXT
from equisymbol.phrase_ink.alphabet import MAX_MARKS


class Outside(ValueError):
    """A complete request cannot be represented. Do not truncate."""


@dataclass(frozen=True)
class Request:
    ids: tuple
    before: int
    sites: tuple
    actions: tuple

    def __post_init__(self):
        if (
            not 0 < self.before < len(self.ids) - 1
            or not 1 <= len(self.sites) <= 12
            or len(self.ids) + MAX_MARKS > CONTEXT
        ):
            raise Outside("No valid positions")
        if self.sites != tuple(sorted(set(self.sites))) or len(self.sites) != len(
            self.actions
        ):
            raise ValueError("Check illustration order and action indices")
        if any(
            not 0 < j < self.before or self.ids[j] != a
            for j, a in zip(self.sites, self.actions, strict=True)
        ):
            raise ValueError("A drawing has lost its address")

    @classmethod
    def from_packet(cls, book, source, question, positions):
        if not positions or any(not (0 <= k < len(source)) for k in positions):
            raise Outside("No available drawing")
        table = {}

        def sequence(ink):
            for g in ink.reading.cells:
                key = pixels(g)
                named = book.base.ink.inverse.get(key)
                if named is not None:
                    if not pages.same(g, book.base.ink.mark(named)):
                        raise ValueError("Alias in the permanent set")
                    yield named
                else:
                    found = table.setdefault(key, (len(table), g))
                    if not pages.same(g, found[1]):
                        raise ValueError("Alias in the temporary set")
                    yield book.first + found[0]

        p = tuple(sequence(source))
        q = tuple(sequence(question))
        if len(table) > pages.CAP:
            raise Outside("More than 128 unnamed forms")
        left = pages.split(book.base, p)
        right = pages.split(book.base, q)
        head = book.prefix + left + book.boundary
        full = head + right + book.abc.suffix
        idx = 0
        points = {}
        for i, t in enumerate(left, len(book.prefix)):
            run = book.abc.paths[t]
            if not run or run != p[idx : idx + len(run)]:
                raise ValueError("Lossy input compression")
            if t >= book.offset:
                points[idx] = i
            idx += len(run)
        if idx != len(p):
            raise ValueError("Incomplete field")
        if any(k not in points for k in positions):
            raise Outside("The drawing needs a local address")
        coords = tuple(points[k] for k in positions)
        return cls(full, len(head) - 1, coords, tuple(full[i] for i in coords))

    def verify(self, book, source, question, positions):
        # Independent confirmation through the public camera-to-answer path.
        native = book.open(source.eqr, question.eqr)
        ex = native.inspect(source.eqr, question.eqr)
        if (
            self.ids != ex.line
            or self.before != len(book.prefix) + ex.left + len(book.boundary) - 1
        ):
            raise ValueError("Difference from the standard reading prompt")
        for k, t in zip(positions, self.actions, strict=True):
            glyph = native.ink.mark(book.abc.paths[t][0])
            if glyph != source.reading.cells[k]:
                raise ValueError("Wrong local mark")


def rotary_part(model, location, dtype):
    return [
        v[0, 0]
        .index_select(0, location.flatten())
        .reshape(*location.shape, -1)
        .to(dtype)[:, None]
        for v in (model.cosine, model.sine)
    ]


def extract(model, block, packed, queries, sites):
    """Use the identical post-LoRA projections and rotary frequencies as the layer."""
    config = block.shape
    b, width, _ = packed.shape
    n, d, h = config.heads, config.head, config.kv
    if len(queries) != b or len(sites) != b or n % h:
        raise ValueError("Bad request shape")
    values = packed.view(b, width, n + 2 * h, d)
    rows = torch.arange(b, device=values.device)[:, None]
    raw = values[rows, queries, :, :][:, :, :n].transpose(1, 2)
    rawk = values[rows, sites, :, :][:, :, n : n + h].transpose(1, 2)
    q = rotate(norm(raw, block.query), *rotary_part(model, queries, raw.dtype))
    k = rotate(norm(rawk, block.key), *rotary_part(model, sites, rawk.dtype))
    z = (
        q.float()[:, :, :, None, :]
        * k.float().repeat_interleave(n // h, dim=1)[:, :, None, :, :]
    ).sum(-1) / math.sqrt(d)
    return z.permute(0, 2, 3, 1).contiguous()


@dataclass(frozen=True)
class Observation:
    scores: np.ndarray
    heads: np.ndarray

    def __post_init__(self):
        if (
            self.heads.ndim != 3
            or self.heads.shape[:2] != (2, len(self.scores))
            or self.scores.ndim != 1
        ):
            raise ValueError("Expected two observations for each candidate")
        if not all(np.isfinite(x).all() for x in (self.scores, self.heads)):
            raise ArithmeticError("Nonfinite reading")


@torch.inference_mode()
def observe(net, batch, verify=False):
    """Prompt ending immediately before the typed question and at the response."""
    if not batch:
        raise ValueError("Supply questions")
    device = net.output.device
    width = max(len(x.ids) for x in batch)
    length = max(len(x.sites) for x in batch)

    def indices(items, n):
        return torch.tensor(
            [x + (0,) * (n - len(x)) for x in items], device=device, dtype=torch.long
        )

    ids = indices((x.ids for x in batch), width)
    sites = indices((x.sites for x in batch), length)
    actions = indices((x.actions for x in batch), length)
    pos = torch.tensor([(x.before, len(x.ids) - 1) for x in batch], device=device)
    selected = []

    def see(layer, block):
        def read(module, args, output):
            if layer != len(selected):
                raise RuntimeError("Overlapping or reordered reader")
            selected.append(extract(net, block, output, pos, sites))

        return read

    handles = []
    try:
        for i, block in enumerate(net.layers):
            handles.append(block.qkv.register_forward_hook(see(i, block)))
        h, _ = net.hidden(ids)
    finally:
        for x in handles:
            x.remove()
    if len(selected) != len(net.layers):
        raise ValueError("Missing observation")
    all_heads = torch.cat(selected, dim=-1).float().cpu().numpy()
    last = torch.arange(len(batch), device=device)
    raw = net.head(h[last, pos[:, 1]]).float()
    if verify:
        from equisymbol.phrase_ink.write import begin

        plain, _ = begin(net, [x.ids for x in batch])
        if not torch.equal(raw, plain.float()):
            raise ValueError("Recording changed the ordinary scores")
    scores = raw.gather(1, actions).cpu().numpy()
    return [
        Observation(v[: len(r.sites)].copy(), f[:, : len(r.sites)].copy())
        for r, v, f in zip(batch, scores, all_heads, strict=True)
    ]
