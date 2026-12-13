"""Read continuous, untranscribed pages via a language-conditioned shift of visual attention.

Every key is a position in an actual stream. The optional output route consumes
the same strictly causal attention used by the input residuals. All absent mass,
including shifts to inaccessible positions, is returned to the content branch.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .stream_codec import V, START, END, USER, PICTURE, ASSISTANT, PAD
from .stream_folio import Folio
from .stream_interleaved import Adapter, Keys, Scores
from .stream_local_words import Bound, Line, Message
from .stream_match_router import Routed
from .stream_mix_decode import Prompt
from .stream_visual_match import CHANNELS, OLD, SENSOR

MAXIMUM = 1024
ACTIONS = 8
NHOOD = 5


def bind(message, lexicon):
    """Message.bind with the same roles and first appearance order on longer pages."""
    objects = {}
    prompt = [START]
    for role, line in ((PICTURE, message.page), (USER, message.user)):
        if line is None:
            continue
        for x in line.pieces:
            if isinstance(x, int):
                objects.setdefault(x, len(objects))
        prompt.extend([role, *line.words(lexicon, objects), END])
    prompt.append(ASSISTANT)
    target = []
    if message.answer is not None:
        if any(isinstance(x, int) and x not in objects for x in message.answer.pieces):
            raise ValueError("A source drawing is absent")
        target.extend([*message.answer.words(lexicon, objects), END])
    b = Bound(tuple(prompt), tuple(target), tuple(objects))
    if not b.objects or b.length > MAXIMUM or len(b.positions) > MAXIMUM:
        raise ValueError("Missing drawings or oversized prompt")
    return b


def packet(joint, page, question):
    """Build both inputs through the shared carrier with no readings or locations."""
    cells = []
    addresses = {}

    def line(x):
        if isinstance(x, str):
            x = joint.alphabet.spelling.render(x.encode("utf8"))
        if not isinstance(x, Folio) or not len(x):
            raise ValueError("A visible page and question are required")
        got, route = joint.transfer(x.strip_labels())
        words = []
        text = []

        def flush():
            if text:
                words.append("".join(text))
                text.clear()

        for z in got.cells.cells:
            if z.text is not None:
                text.append(z.text)
            else:
                flush()
                a = (z.width, z.height, z.rgba)
                address = addresses.setdefault(a, len(addresses))
                if address == len(cells):
                    cells.append(z.anonymous())
                words.append(address)
        flush()
        return Line(tuple(words)), route

    pg, p = line(page)
    q, u = line(question)
    msg = Message(q, pg)
    sample = bind(msg, joint.alphabet.encode)
    if sample.objects != tuple(range(len(cells))):
        raise ArithmeticError("Physical address order has changed")
    return sample, Folio(tuple(cells)), (p, u)


@dataclass
class PageMemory(Routed):
    def retrieval(self):
        # Both branches are frozen. Cache their combined temporal law, not output rows.
        if not hasattr(self, "temporal"):
            self.temporal = super().retrieval()
        return self.temporal

    def hide(self):
        return PageMemory(
            self.index,
            self.present,
            self.objects,
            torch.zeros_like(self.features),
            torch.zeros_like(self.coordinates),
            self.compare,
        )


def pack(samples, views, router, *, teach=False):
    """Bind only prompt occurrences. Decoder feedback is never a new source key."""
    if not samples or views.ndim != 2 or views.shape[1] != CHANNELS or views.requires_grad:
        raise ValueError("Provide frozen pairs of observations")
    if router is not None and (router.training or any(x.requires_grad for x in router.parameters())):
        raise ValueError("Use frozen query routing")
    m = max(len(s.objects) for s in samples)
    n = max(len(s.positions) for s in samples)
    t = max((s.length if teach else len(s.prompt)) for s in samples)
    if n > MAXIMUM or not n or t > MAXIMUM or not t:
        raise ValueError("Invalid section")
    pos = np.zeros((len(samples), n), np.int64)
    obj = np.zeros_like(pos)
    bank = np.zeros((len(samples), m), np.int64)
    length = np.zeros(len(samples), np.int64)
    tokens = np.full((len(samples), t), PAD, np.int64)
    for i, b in enumerate(samples):
        if not b.objects or min(b.objects) < 0 or max(b.objects) >= len(views):
            raise ValueError("Unbound appearance")
        if (
            teach
            and (len(b.target) != 2 or b.target[-1] != END or not V <= b.target[0] < V + len(b.objects))
        ) or (not teach and b.target):
            raise ValueError("Unexpected answer data")
        length[i] = len(b.prompt)
        seq = b.prompt + (b.target[:-1] if teach else ())
        tokens[i, : len(seq)] = seq
        inds = b.positions
        slots = tokens[i, list(inds)] - V
        if not inds or inds[0] <= 0 or set(slots) != set(range(len(b.objects))):
            raise ValueError("Unbound position")
        pos[i, : len(inds)] = inds
        obj[i, : len(inds)] = slots
        bank[i, : len(b.objects)] = b.objects

    def tensor(v):
        return torch.from_numpy(v).to(views.device)

    times = tensor(pos)
    base, extra = views[tensor(bank)].split((OLD, SENSOR), dim=-1)
    memory = PageMemory(times, times > 0, tensor(obj), base.contiguous(), extra.contiguous(), router)
    return Prompt(tensor(tokens), tensor(length), memory)


def basis(n, like):
    """Balanced orthogonal rows without the constant Walsh word, up to context length."""
    if not 1 <= n <= MAXIMUM:
        raise ValueError("Bad picture count")
    width = 1 << n.bit_length()
    h = like.new_ones(1, 1)
    while h.shape[0] < width:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h[1 : n + 1] / math.sqrt(width)


def dispatch(source, weights, live):
    """Move a subprobability in either direction; missing destinations lose their mass."""
    if weights.shape != (len(source), NHOOD) or source.shape != live.shape or source.ndim != 2:
        raise ValueError("One five-tap law per query")
    padded = F.pad(source.masked_fill(~live, 0), (2, 2))
    # For offset +1 at position k use source[k-1]. No circular boundary.
    addressed = padded.unfold(1, 5, 1)
    return (addressed * weights.flip(1)[:, None, :]).sum(-1).masked_fill(~live, 0)


def fuse(content, arriving, mask):
    """Log of the normalized mixture, including a stable fallback for extreme logits."""
    logp = content.masked_fill(~mask, -torch.inf).log_softmax(-1)
    u = arriving.masked_fill(~mask, 0)
    retained = (1 - u.sum(-1, keepdim=True)).clamp_min(1e-6)
    a = logp + retained.log()
    b = u.clamp_min(torch.finfo(u.dtype).tiny).log()
    # Avoid logaddexp(-inf, -inf) in derivatives of padding.
    return torch.where(u > 0, torch.logaddexp(a, b), a)


class Transport(nn.Module):
    def __init__(self, width, key_dim=96):
        super().__init__()
        self.anchor = nn.Linear(width, key_dim, bias=False)
        self.mix = nn.Linear(width, NHOOD + 1)

    def forward(self, h, keys, owner=None):
        occ = keys.occurrences
        z = self.anchor(h).float() / math.sqrt(keys.values.size(-1))
        weights = self.mix(h).float().softmax(-1)[:, :-1] * 0.99
        with torch.autocast(h.device.type, enabled=False):
            earlier = occ.retrieval()[:, :, :-1]
            k, live = keys.values, occ.present
            if owner is not None:
                k, live, earlier = k[owner], live[owner], earlier[owner]
            scores = (z[:, None, :] @ k.transpose(1, 2)).squeeze(1).masked_fill(~live, -torch.inf)
            a = scores.softmax(-1)
            matched = (a[:, None, :] @ earlier).squeeze(1)
            return dispatch(matched, weights, live), live


class PageReader(Adapter):
    def __init__(self, config, shifted=False):
        super().__init__(config, OLD)
        self.displacement = Transport(config.width) if shifted else None

    def keys(self, states, occ=None, *, use_field=False):
        keys = super().keys(states, occ, use_field=False)
        if use_field:
            keys.basis = basis(keys.values.size(1), keys.values)
        return keys

    def score(self, table, h, keys, owner=None, edit=None):
        base = super().score(table, h, Keys(keys.values, keys.occurrences), owner)
        live = keys.occurrences.present if owner is None else keys.occurrences.present[owner]
        slots = base.slots
        if self.displacement is not None:
            mass, live = self.displacement(h, keys, owner)
            slots = fuse(slots, mass, live)
        if keys.basis is None:
            if edit is not None:
                raise ValueError("Choose a field before editing")
            return Scores(base.words, base.gate, slots, base.ids)
        with torch.autocast(h.device.type, enabled=False):
            field = slots.masked_fill(~live, 0) @ keys.basis
            if edit is not None:
                value = edit(field.clone())
                if (
                    value.shape != field.shape
                    or value.dtype != field.dtype
                    or not torch.isfinite(value).all()
                ):
                    raise ValueError("Invalid changed picture law")
                field = value
            visible = (field @ keys.basis.T).masked_fill(~live, -torch.inf)
        return Scores(base.words, base.gate, visible, base.ids, field)
