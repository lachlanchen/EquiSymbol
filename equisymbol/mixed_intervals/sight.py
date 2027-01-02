"""Observe all runs during one causal pass. Preserve boundaries in individual glyphs."""

from dataclasses import dataclass
import unicodedata
import numpy as np
import torch
from equisymbol.answer_runs.tape import CONTEXT
from equisymbol.phrase_ink.alphabet import MAX_MARKS, MAX_WIDTH
from equisymbol.marked_paragraphs import sight
from equisymbol.paired_stream import PairedStrip
from equisymbol.ink_translation.addresses import pixels
from .edges import HEADS, AUX


class Outside(ValueError):
    """The request cannot enter the fixed reader."""


@dataclass(frozen=True)
class Query:
    ids: tuple
    start: int
    end: int

    def __post_init__(self):
        if not 0 < self.start < self.end < len(self.ids):
            raise ValueError("Incomplete page")
        if len(self.ids) + MAX_MARKS > CONTEXT:
            raise Outside("width")

    @classmethod
    def from_ids(cls, book, ids, before):
        if (
            tuple(ids[: len(book.prefix)]) != book.prefix
            or tuple(ids[before + 1 - len(book.boundary) : before + 1]) != book.boundary
        ):
            raise ValueError("Incorrect prompt")
        return cls(tuple(ids), len(book.prefix), before + 1 - len(book.boundary))

    @classmethod
    def open(cls, book, page, question=None):
        tape = book.open(page, page if question is None else question)
        if tape.overflow:
            raise Outside("register")
        p = tape.observed(page)
        head = book.prefix + tape.compress(p) + book.boundary
        line = (
            head
            if question is None
            else head + tape.compress(tape.observed(question)) + book.abc.suffix
        )
        record = cls.from_ids(book, line, len(head) - 1)
        if record.glyphs(book) != p:
            raise ValueError("The compressed field lost a mark")
        return record

    @property
    def runs(self):
        return self.ids[self.start : self.end]

    def glyphs(self, book):
        return tuple(j for k in self.runs for j in book.abc.paths[k])

    def blind(self, book):
        return Query(self.ids[: self.end + len(book.boundary)], self.start, self.end)


def marks(book, item, scores):
    """The leading action may start midway through the compressed page run."""
    abc = book.abc
    names = book.base.ink.names
    paths = abc.paths
    ids = item.glyphs(book)
    choices = abc.indices
    n = len(ids)
    features = np.empty((n, AUX), np.float16)
    runs = np.empty(n, np.int16)
    active = (
        max([book.offset - 1] + [k for k in item.ids if book.offset <= k < abc.count])
        + 1
    )
    if (
        active > abc.count
        or scores.shape != (abc.count,)
        or not np.isfinite(scores[:active]).all()
    ):
        raise ValueError("Bad first step")
    # Limit the maximum to the visible permanent and local choices, plus stop.
    scaled = np.maximum(scores[:active] - scores[:active].max(), -40.0) / 10.0
    i = 0
    for j, run in enumerate(item.runs):
        width = len(paths[run])
        for k, code in enumerate(paths[run]):
            single = choices[(code,)]
            best = single
            for m in range(2, min(n - i, MAX_WIDTH) + 1):
                nxt = choices.get(ids[i : i + m])
                if nxt is not None and scores[nxt] > scores[best]:
                    best = nxt
            local = code >= book.first
            ch = names[code] if not local else "\ufffc"
            category = unicodedata.category(ch) if len(ch) == 1 else "So"
            features[i] = (
                scaled[run],
                scaled[single],
                scaled[best],
                len(paths[best]) / MAX_WIDTH,
                k == 0,
                k == width - 1,
                k / MAX_WIDTH,
                (width - k - 1) / MAX_WIDTH,
                width / MAX_WIDTH,
                i / n,
                (n - i) / n,
                local,
                ch.isspace(),
                ch.isdigit(),
                ch.islower(),
                ch.isupper(),
                ch.isalpha(),
                category.startswith("P"),
                category.startswith("S"),
                category == "Lo",
            )
            runs[i] = j
            i += 1
    if i != n or not np.isfinite(features).all():
        raise ArithmeticError("Loss of local data")
    return features, runs


def quantize(z):
    if z.ndim != 2 or z.shape[-1] != HEADS or not np.isfinite(z).all():
        raise ArithmeticError("Expected finite per-run products")
    return np.rint(8 * (z - z.mean(0, keepdims=True))).clip(-127, 127).astype(np.int8)


@torch.inference_mode()
def observe(net, book, items, verify=False):
    if not items:
        raise ValueError("Empty reading")
    n = max(len(x.ids) for x in items)
    width = max(len(x.runs) for x in items)
    device = net.output.device
    ids = torch.tensor([x.ids + (0,) * (n - len(x.ids)) for x in items], device=device)
    keys = torch.tensor(
        [tuple(range(x.start, x.end)) + (0,) * (width - len(x.runs)) for x in items],
        device=device,
    )
    q = torch.tensor([[len(x.ids) - 1] for x in items], device=device)
    blocks = []

    def inspect(i, layer):
        def tap(module, args, packed):
            if len(blocks) != i:
                raise RuntimeError("Overlapping forward passes")
            blocks.append(sight.extract(net, layer, packed, q, keys)[:, 0])

        return tap

    hooks = []
    try:
        for i, layer in enumerate(net.layers):
            hooks.append(layer.qkv.register_forward_hook(inspect(i, layer)))
        h, _ = net.hidden(ids)
    finally:
        for hook in hooks:
            hook.remove()
    if len(blocks) != len(net.layers):
        raise RuntimeError("Missing heads")
    z = torch.cat(blocks, dim=-1).cpu().numpy()
    scores = net.head(h[torch.arange(len(items), device=device), q[:, 0]]).float()
    if verify:
        from equisymbol.phrase_ink.write import begin

        actual, _ = begin(net, [x.ids for x in items])
        if not torch.equal(scores, actual.float()):
            raise ValueError("Observation changed a logit")
    return [
        (quantize(a[: len(x.runs)]), *marks(book, x, s))
        for a, x, s in zip(z, items, scores.cpu().numpy(), strict=True)
    ]


def render(book, page, interval):
    paper = PairedStrip.loads(page)
    reply = paper.select(interval.start, interval.stop)
    direct = book.base.ink
    # The display can show the original crop for any cell lacking a label.
    names = [
        direct.names[direct.inverse.get(pixels(x), 1)] or "\ufffc"
        for x in reply.reading.cells
    ]
    return reply.eqr, "".join(names)
