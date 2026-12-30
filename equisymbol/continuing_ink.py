"""A causal visual writer over a uniquely addressed, overlapping page.

The Root reader is shared with the quotation route. Its final selection
block exposes both local visual vectors and question-conditioned states.
The only object passed between the two models is an aligned field of marks.
"""

from __future__ import annotations
from contextlib import contextmanager
from typing import NamedTuple
import math
import torch
from torch import nn
from torch.nn import functional as F

from .reading_on import filter as law
from .reading_on.model import Block, D
from .phrase_reader import LOCAL

LIMIT = 192
SHORT = 14
DEPTH = D + LOCAL + SHORT


def frame_codes(actions):
    """Zero is stop. Row actions encodes an input-only mark in the prefix."""
    if not 2 <= actions <= 4094:
        raise ValueError("Use 2 through 4094 output actions")
    h = torch.ones(1, 1)
    while h.size(0) < actions + 2:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h[1 : actions + 2].contiguous()


class View(NamedTuple):
    signal: torch.Tensor
    question: torch.Tensor
    owned: torch.Tensor


def context(pick, value):
    field, state, local, group, valid = pick
    spatial = state.gather(1, group[..., None].expand(-1, -1, D))
    page = value.legal
    question = value.origin < 0
    energy = value.span.logsumexp(-1)
    strength = energy - energy.amax(1, keepdim=True)
    weight = value.span.argmax(-1)
    local_effect = torch.stack(
        (
            question.float(),
            page.float(),
            value.location,
            strength.masked_fill(~page, 0.0),
            weight.float() / value.span.size(-1),
            value.first[:, None].expand_as(energy),
        ),
        -1,
    )
    global_effect = value.word[:, None].expand(-1, group.size(1), -1)
    scores = torch.cat((local_effect, global_effect), -1)
    vectors = torch.cat((spatial.float(), local.float(), scores), -1)
    assert vectors.shape[-1] == DEPTH
    return View(vectors, question & valid, page & valid)


@contextmanager
def observations(net):
    """For use with one locked reader and ordinary eager forwards only."""
    held = []
    views = []

    def before(_, args):
        if held:
            raise RuntimeError("Nested reader")
        held.append(args)

    def after(_, args, result):
        views.append(context(held.pop(), result))

    pre = net.base.pick.register_forward_pre_hook(before)
    post = net.register_forward_hook(after)
    try:
        yield views
    finally:
        post.remove()
        pre.remove()


def ownership(view, docs, first, offset, count, width):
    """Reindex owner sites from each view to a full question, gap, page.

    docs identifies the source of each row. offset is its page origin.
    Invalid entries write only the one discarded cell after the batch.
    """
    q, legal = view.question, view.owned
    slot = torch.arange(q.size(1), device=q.device)[None, :]
    owner = q & first[:, None]
    to = torch.where(q, slot, slot + 1 + offset[:, None])
    index = docs[:, None] * width + to
    index = index.masked_fill(~(owner | legal), count * width)
    # Index zero in the inverse is the gap (or outer padding).
    back = torch.zeros(count * width + 1, device=q.device, dtype=torch.long)
    order = torch.arange(1, index.numel() + 1, device=q.device)
    back.scatter_(0, index.flatten(), order)
    return back[:-1].view(count, width)


def merge(features, back):
    dense = features.flatten(0, 1).index_select(0, (back.flatten() - 1).clamp_min(0))
    dense = dense.view(*back.shape, *features.shape[2:])
    shape = (*back.shape, *([1] * (features.ndim - 2)))
    return dense.masked_fill(back.view(*shape) == 0, 0)


def stack(views, plan, q, n):
    """One call to the ordinary product, with one view per reader window."""
    if not views or len(views) != len(plan):
        raise ValueError("Missing hidden views")
    left = 0
    heads = []
    for i, (w, v) in enumerate(zip(plan, views, strict=True)):
        if w.first != left or w.stop <= w.first:
            raise ValueError("Noncontiguous ownership")
        a, b = w.bounds
        if not i:
            heads.extend((v.signal[0, :q], v.signal.new_zeros((1, DEPTH))))
        heads.append(v.signal[0, q + a : q + b])
        left = w.stop
    signals = torch.cat(heads, 0)
    if left != n or len(signals) != q + n + 1:
        raise ValueError("Lost address")
    return signals


class Memory(NamedTuple):
    mask: torch.Tensor
    layers: tuple
    keys: torch.Tensor
    evidence: torch.Tensor
    start: torch.Tensor


class Writer(nn.Module):
    def __init__(self, actions, carry):
        super().__init__()
        self.size = actions
        self.carry = carry
        self.register_buffer("code", frame_codes(actions), persistent=False)
        width = self.code.shape[-1]
        self.input = nn.Linear(width, D, bias=False)
        self.phrase = nn.LayerNorm(D)
        self.optical = nn.LayerNorm(LOCAL)
        self.project = nn.Linear(DEPTH, D)
        self.mix = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.GELU())
        self.local = nn.Conv1d(D, D, 5, padding=2, groups=D)
        self.normalize = nn.LayerNorm(D)
        self.transform = nn.Linear(D, D)
        self.lens = nn.Linear(D, SHORT)
        self.begin = nn.Parameter(torch.empty(D))
        nn.init.normal_(self.begin, std=0.1)
        self.position = nn.Parameter(torch.empty(LIMIT + 1, D))
        nn.init.normal_(self.position, std=0.1)
        self.layers = nn.ModuleList(Block(True) for _ in range(2))
        self.final = nn.LayerNorm(D)
        self.point = nn.Linear(D, D)
        self.selector = nn.Linear(D, 2)
        self.literal = nn.Linear(D, width)
        self.future = nn.Linear(D, width)
        nn.init.zeros_(self.selector.weight)
        nn.init.constant_(self.selector.bias, 0.5)
        with torch.no_grad():
            self.lens.weight.zero_()
            self.lens.bias.zero_()

    def embedding(self, x):
        return F.embedding(x.clamp_max(self.size), self.code)

    def prepare(self, x, signal):
        phrase, optical, scores = signal.split((D, LOCAL, SHORT), -1)
        evidence = (scores / 4.0).tanh()
        features = torch.cat((self.phrase(phrase), self.optical(optical), evidence), -1)
        h = self.project(features) + self.input(self.embedding(x))
        valid = x != 0
        u = self.mix(h).masked_fill(~valid[..., None], 0)
        h = self.normalize(h + self.local(u.transpose(1, 2)).transpose(1, 2))
        start = (h * valid[..., None]).sum(1, keepdim=True) / valid.sum(
            1, keepdim=True
        )[..., None]
        return Memory(
            valid[:, None, None, :],
            tuple(layer.context(h) for layer in self.layers),
            self.transform(h),
            evidence.transpose(1, 2),
            start,
        )

    def scores(self, context, x, prefix, index=0, cache=None):
        h = self.input(self.embedding(prefix))
        if not index:
            h = torch.cat((context.start + self.begin[None, None], h[:, 1:]), 1)
        h = h + self.position[index : index + h.size(1)][None]
        for i, layer in enumerate(self.layers):
            h = layer(
                h, context.mask, context.layers[i], None if cache is None else cache[i]
            )
        h = self.final(h)
        pointer = (self.point(h) @ context.keys.transpose(1, 2)) / math.sqrt(
            D
        ) + self.lens(h) @ context.evidence
        pointer = pointer.float().masked_fill((x == 0)[:, None], -torch.inf)
        # All literal prototypes have unit norm.
        literal = (
            self.literal(h) @ self.code[: self.size].T / math.sqrt(self.code.size(-1))
        )
        return literal.float(), pointer, self.selector(h).float(), h

    def forward(self, x, signal, y, mask, *, accelerated=True):
        """One negative log score per mark and one causal forecast loss."""
        context = self.prepare(x, signal)
        a, b, g, h = self.scores(context, x, F.pad(y[:, :-1], (1, 0)))
        gen, point, gate = law.proposal(a, b, g, self.carry)
        drawn = gen.gather(2, y[:, :, None]).squeeze(2)
        logp = law.likelihood(x, y, point, drawn, gate, accelerated)
        target, valid = future_codes(self.embedding(y), mask)
        prediction = (self.future(h).float() - target).square().mean(-1)
        return -logp.masked_fill(~mask, 0), prediction.masked_fill(~valid, 0)

    @torch.inference_mode()
    def generate(self, x, signal, capacity, *, disable=False, limit=LIMIT, cache=True):
        if self.training or not 1 <= limit <= LIMIT or capacity < self.size:
            raise ValueError("Restore a complete writer in evaluation mode")
        if (
            x.shape[1] > 4353
            or x.min() < 0
            or x.max() >= capacity
            or (x <= 0).all(1).any()
        ):
            raise ValueError("Invalid source")
        context = self.prepare(x, signal)
        post = torch.zeros_like(x, dtype=torch.float32)
        state = [[] for _ in self.layers] if cache else None
        history = []
        prefix = torch.zeros((len(x), 1), dtype=torch.long, device=x.device)
        live = torch.ones(len(x), dtype=torch.bool, device=x.device)
        for t in range(limit + 1):
            a, b, g, _ = self.scores(context, x, prefix, t if cache else 0, state)
            gen, pointer, rate = law.proposal(
                a[:, -1], b[:, -1], g[:, -1], self.carry and not disable
            )
            mark, post, route, source, prob, part, draw, dist = law.write(
                post, x, gen, pointer, rate, capacity
            )
            history.append(
                torch.stack(
                    [mark, route, source, prob, part, draw, rate, dist.sum(-1)], -1
                )
            )
            live = live & (mark != 0)
            prefix = mark[:, None] if cache else torch.cat((prefix, mark[:, None]), 1)
            if t % 4 == 3 and not live.any():
                break
        return torch.stack(history, 1)


def future_codes(z, mask):
    """Predict the next four target representations after the current one."""
    targets = z * mask[..., None]
    c = targets.cumsum(1)
    lengths = mask.cumsum(1)
    right = (torch.arange(z.size(1), device=z.device) + 4).clamp_max(z.size(1) - 1)
    n = lengths.index_select(1, right) - lengths
    return (c.index_select(1, right) - c) / n.clamp_min(1)[..., None], n > 0
