"""Ask the small visual reader about a complete, untranscribed document."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F

from .stream_scroll import (
    Address,
    Diagnostics,
    CAPACITY,
    WIDTH,
    WINDOWS,
    ARMS,
    windows,
    combine,
    best,
    check,
)
from .stream_glance import Selector, STRIDE, AREA, RANK, pack, ungroup
from .stream_glance_reader import Reader
from .stream_folio import Folio, LIMIT
from .stream_visual_encoder import TURN, GLYPH, pick, angles
from .stream_visual_quotation import blank_question
from .stream_attention_transfer import SIDE, positions, pairs, LENGTH
from .stream_image_pointer import Page, joint
from .stream_unlabelled_reader import Input

BATCH = 8


@dataclass(frozen=True)
class Answer:
    visual: Folio
    packet: bytes
    left: int
    score: float

    @property
    def right(self):
        return self.left + len(self.visual)


def deliver(cells, winner):
    """The protected coordinate is the only data passed from selection to copying."""
    packet = winner.address.pack()
    recovered, errors = Address.receive(packet)
    if any(errors) or recovered != winner.address:
        raise ArithmeticError("Failed internal address round trip")
    return Answer(recovered.cells(cells), packet, recovered.left, winner.score)


def layout(index, q):
    """Extend the same 18 visual descriptors. Saturate the single physical length byte."""
    if max(q, len(index) - q) <= 1024:
        return positions(index, q)
    out = np.empty((len(index), SIDE), dtype=np.uint8)
    for part, kind in ((out[:q], 255), (out[q:], 0)):
        n = len(part)
        t = np.arange(n)
        part[:, 0] = kind
        part[:, 1] = 255 * (t == 0)
        part[:, 2] = 255 * (t == n - 1)
        part[:, 3] = np.rint(255 * t / max(1, n - 1))
        part[:, 4] = np.rint(255 / np.sqrt(t + 1))
        part[:, 5] = np.rint(255 / np.sqrt(n - t))
        part[:, 6] = min(255, round(255 * n / 1024))
        part[:, 7] = 255 * (t % LENGTH == 0)
    out[:, 8:] = 255 * pairs(index, q)
    return out


def extended_view(reader, question, source):
    """One query and one long source. Distinct ink is measured once."""
    if not (0 < len(question) <= 576 and 0 < len(source) <= LIMIT):
        raise ValueError("Global control supports a single folio and a question up to 576 cells")
    cells = []
    ids = []
    seen = {}
    for g in (*question.cells, *source):
        key = (g.width, g.height, g.rgba)
        ix = seen.get(key)
        if ix is None:
            cells.append(g)
            ix = seen[key] = len(cells)
        ids.append(ix)
    array = np.asarray(ids, dtype=np.int32)
    features = layout(array, len(question))
    code = np.zeros((1 + len(cells), AREA), dtype=np.uint8)
    code[1:] = reader.planes(cells)

    def tensor(x):
        return torch.as_tensor(x, device=reader.device)

    sizes = tensor([[len(question), len(source)]])
    page = Page(tensor(array[None]), tensor(features[None]), None, sizes)
    return Input(page, tensor(code).float().div_(255).half().float())


@lru_cache(maxsize=4)
def rotations(cfg, count, device):
    # Compute the same frequencies as the training implementation, on CPU.
    return angles(replace(cfg, groups=max(cfg.groups, (count + 255) // 256 * 256))).to(device)


def global_band(net, view, q):
    """The original three turns, shifts, padding and layers on a longer physical row.

    One row at a time so padding is limited to the final incomplete group.
    There is no learned extension and no change to a checkpoint's rotary cache.
    """
    page, bank = view.page, view.bank
    size = page.source.size(1)
    t = ((size + 3 + STRIDE - 1) // STRIDE) * STRIDE
    device = bank.device
    at = torch.arange(t, device=device)[None]
    restored = torch.arange(size, device=device)[None]
    restored = restored + 1 + (restored >= q).long()
    mapping = (at - 1 - (at > q + 1).long()).clamp(0, size - 1)
    live = at <= size + 2
    turns = (at == 0) | (at == q + 1) | (at == size + 2)
    field = net.field
    zero = page.source == 0
    image = bank[page.source].masked_fill(zero[..., None], 0)
    pos = page.layout.float() / 255
    # The PAD embedding is discarded at every stage, including before the skip.
    role = torch.where(turns, TURN, GLYPH)
    seen = field.eye(pick(image, mapping))
    start = torch.where(turns[..., None], field.special(role).to(seen.dtype), seen)
    side = pick(pos, mapping).masked_fill(turns[..., None], 0)
    start = (start + net.early(side).to(start.dtype)).masked_fill(~live[..., None], 0)
    cells = start
    cfg = field.shape.configuration
    cs = rotations(cfg, t // STRIDE + 1, device)
    for i, offset in enumerate(field.shape.shifts):
        x, mask = pack(cells, live, offset)
        x = x + field.phase[i].to(x.dtype)
        for block in field.blocks:
            x = block(x, cs[:, :, : x.size(1)], mask[:, None, None, :])
        cells = ungroup(x, offset, t).masked_fill(~live[..., None], 0)
    grouped = field.norm(cells.reshape(1, t // STRIDE, -1))
    trunk = field.split(grouped).reshape(1, t, -1)
    context = F.pad(start, (0, 0, 1, 1)).unfold(1, 3, 1).transpose(2, 3).reshape(1, t, -1)
    values = field.output(trunk + field.detail(context)).masked_fill(~live[..., None], 0)
    h = pick(values, restored) + net.late(pos)
    a, z, u, v = net.ends(h).split((1, 1, RANK, RANK), -1)
    scores = joint(a[..., 0], z[..., 0], u, v, net.length, page.sizes[:, 0], page.sizes.sum(1))
    return scores.reshape(1, size, WIDTH)[0, q:].contiguous().cpu().numpy()


class Scroll:
    """Serve any supported selection path without consulting text labels."""

    def __init__(self, reader):
        if not isinstance(reader.layer, Selector) or reader.arm != "shift" or reader.layer.training:
            raise ValueError("Scroll requires a frozen shifted reader")
        self.reader = reader

    @classmethod
    def load(cls, fit, **options):
        return cls(Reader.load("shift", fit, **options))

    def _bands(self, q, cells, windows_, erased, record):
        for start in range(0, len(windows_), BATCH):
            coords = windows_[start : start + BATCH]
            pairs = [(q, Folio(tuple(cells[a:b]))) for a, b in coords]
            obs = self.reader.observe(pairs)
            page, bank = obs.page, obs.bank
            if erased:
                page = blank_question(page)
            z = self.reader.layer(page, bank)
            bands = z.reshape(len(pairs), -1, WIDTH)[:, len(q) :].contiguous().cpu().numpy()
            for (a, b), full in zip(coords, bands, strict=True):
                band = full[: b - a]
                if record is not None:
                    record("window", a, band)
                yield band

    @torch.inference_mode()
    def predict(self, question, source, arms=ARMS, *, erased=False, record=None):
        if not isinstance(question, Folio):
            raise ValueError("Question must already be a glyph stream")
        cells = source.cells if isinstance(source, Folio) else source
        if not isinstance(cells, tuple):
            raise ValueError("Expected an immutable glyph stream")
        arms = tuple(arms)
        if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
            raise ValueError("Unknown or repeated reading path")
        n = len(cells)
        qlen = len(question)
        ranges = windows(qlen, n)
        if qlen + n <= CAPACITY:
            band = next(self._bands(question, cells, ranges, erased, record))
            check(band, n)
            answer = deliver(cells, best(band))
            size = int(np.isfinite(band).sum())
            return {k: answer for k in arms}, Diagnostics(1, size, size, 0, 0.0, 0.0)
        out = {}
        stats = None
        selected = tuple(a for a in arms if a in WINDOWS)
        if selected:
            coords = ranges[:1] if selected == ("prefix",) else ranges
            scores = self._bands(question, cells, coords, erased, record)
            winners, stats = combine(qlen, n, scores, selected)
            out.update({k: deliver(cells, v) for k, v in winners.items()})
        if "global" in arms:
            view = extended_view(self.reader, question, cells)
            if erased:
                view = Input(blank_question(view.page), view.bank)
            band = global_band(self.reader.layer, view, qlen)
            check(band, n)
            if record is not None:
                record("global", 0, band)
            out["global"] = deliver(cells, best(band))
        return {k: out[k] for k in arms}, stats

    def select(self, question, source, mode="aligned"):
        return self.predict(question, source, (mode,))[0][mode]
