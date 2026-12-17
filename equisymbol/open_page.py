"""An open visual page, measured before any of the questions are known.

Each instance belongs to one read-only reader on one device. Keep the raw
marks, the compact optical law and its first moment. No answer or question
embedding survives in this object. Use on a single thread like AlphabetReader.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from .alphabet_attention import AlphabetReader
from .uncertain_page import Field, Observation, image
from .visual_features import MIN_POSTERIOR, MAX_VECTORS
from .visual_runs import expected, MAX_CELLS


@dataclass(frozen=True)
class _State:
    keys: torch.Tensor  # observed normalized optical keys, one per center
    gaps: torch.Tensor
    norm: torch.Tensor  # per-center maximum, rescaled sum
    mean: torch.Tensor  # expectation of the visual language projection

    summary: torch.Tensor | None = None  # CUDA reuses the actual winning probability.

    def bytes(self):
        return sum(
            v.untyped_storage().nbytes()
            for v in (self.keys, self.gaps, self.norm, self.mean, self.summary)
            if v is not None
        )


def _measure(x, keys, values, scale, slots, gaps, threshold, block=1024):
    """Stream on the CPU, in the same order as alphabet_attention.sequential."""
    if block < 1 or not len(keys):
        raise ValueError("Need a nonempty visual alphabet and positive block size")
    high = total = weighted = winner = None
    for first in range(0, len(keys), block):
        scores = (x @ keys[first : first + block].T).float() * scale
        peak, candidate = scores.max(-1)
        new = peak if high is None else torch.maximum(high, peak)
        mass = (scores - new[:, None]).exp()
        partial = mass @ values[first : first + block].float()
        normal = mass.sum(-1)
        if high is None:
            winner, total, weighted = candidate, normal, partial
        else:
            adjust = (high - new).exp()
            winner = torch.where(peak > high, candidate + first, winner)
            total = total * adjust + normal
            weighted = weighted * adjust[:, None] + partial
        high = new
    mean = torch.where(gaps[:, None], values[0].float(), weighted / total[:, None])
    which = torch.where(gaps, 0, winner)
    confidence = torch.where(gaps, 1, total.reciprocal())
    member = slots.index_select(0, which)
    choice = torch.where(gaps | ((confidence >= threshold) & (member > 0)), member, -1)
    summary = torch.stack((which.float(), choice.float(), confidence))
    return summary, _State(x, gaps, torch.stack((high, total)), mean)


def _look(state, keys, scale, query, keep):
    high, total = state.norm.unbind()
    scores = (state.keys @ keys.index_select(0, query).T).float() * scale
    p = (scores - high[:, None]).clamp_max_(0).exp() / total[:, None]
    p = torch.where(state.gaps[:, None], (query == 0).float(), p)
    return p.masked_fill_(~keep[None, :], 0).T


def _measure_cuda(x, keys, values, scale, slots, gaps, threshold):
    """Retain the normalizer returned by the original two reduction kernels."""
    from . import alphabet_tiles as t

    m, n = len(x), len(keys)
    groups = t.parts(n)

    def temp(*shape):
        return torch.empty(shape, dtype=torch.float32, device=x.device)

    if not 0 < m <= MAX_VECTORS or not 0 <= threshold <= 1:
        raise ValueError("Invalid optical input length or threshold")
    for v, shape, dtype in (
        (x, (m, 256), torch.float16),
        (keys, (n, 256), torch.float16),
        (values, (n, 128), torch.float16),
        (scale, (), torch.float32),
        (slots, (n,), torch.int64),
        (gaps, (m,), torch.bool),
    ):
        if v.shape != shape or v.dtype != dtype or v.device != x.device or not v.is_contiguous():
            raise ValueError("Invalid optical layout")
    work = temp(m, groups, t.STRIDE)
    norm, mean, picks = temp(2, m), temp(m, 128), temp(3, m)
    ids = torch.empty(m, device=x.device, dtype=torch.long)
    grid = t.triton.cdiv(m, t.ROWS)
    t._blocks[(groups, grid)](
        x,
        keys,
        values,
        scale,
        work,
        m,
        n,
        groups,
        t.ROWS,
        t.COLUMNS,
        t.STRIDE,
        num_warps=4,
        num_stages=1,
    )
    t._merge[(m,)](
        work,
        values,
        slots,
        gaps,
        ids,
        mean,
        picks,
        norm,
        m,
        n,
        groups,
        t.STRIDE,
        float(threshold),
        num_warps=4,
        num_stages=1,
    )
    return picks, _State(x, gaps, norm, mean, picks)


def _look_cuda(state, keys, scale, query, keep):
    from . import alphabet_tiles as t

    m, n, q = len(state.keys), len(keys), len(query)
    if (
        not 1 <= q <= MAX_CELLS
        or query.dtype != torch.long
        or keep.dtype != torch.bool
        or keep.shape != (q,)
        or query.shape != (q,)
    ):
        raise ValueError("Invalid optical query layout")
    if any(z.device != keys.device or not z.is_contiguous() for z in (query, keep)):
        raise ValueError("Invalid question tensor")
    # Three header rows are reserved by the original joint contraction kernel.
    out = torch.empty((q + 3, m), dtype=torch.float32, device=keys.device)
    grid = (t.triton.cdiv(m, t.ROWS), t.triton.cdiv(q, t.COLUMNS))
    t._agreements[grid](
        state.keys,
        keys,
        scale,
        query,
        keep,
        state.gaps,
        state.norm,
        state.summary,
        out,
        m,
        q,
        n,
        t.ROWS,
        t.COLUMNS,
        num_warps=4,
        num_stages=1,
    )
    return out[3:]


@dataclass(frozen=True, eq=False)
class OpenPage:
    """One image, any number of independent questions. Treat the page as read-only.

    The original glyphs are available even when there is no plausible
    transcription. A context limit never truncates the evidence.
    """

    field: Field
    _reader: AlphabetReader
    _state: _State | None

    def __len__(self):
        return len(self.field)

    def stream(self, begin=0, end=None, *, proposed=False):
        """Take the original glyph stream or the reader's proposed forms."""
        return self.field.stream(begin, end, proposed=proposed)

    def storage(self):
        """Array payloads, excluding the shared model, object overhead and scratch."""
        f = self.field
        return dict(
            positions=len(f),
            pixels=f.original.width * f.original.height * len(f.original.getbands()),
            alignment=f.boxes.nbytes + f.confidence.nbytes + f.choices.nbytes,
            features=self._state.bytes() if self._state is not None else 0,
        )

    @torch.inference_mode()
    def observe(self, question):
        r = self._reader
        q = r.model.prepare(question).working.visual
        if not 1 <= len(q) < MAX_CELLS:
            raise ValueError("Use a nonempty question fitting within the reading window")
        if len(q) + len(self) > MAX_CELLS:
            return Observation(self.field, q, None, None, None, None, None, r.empty)
        labels, query, keep, head = r._question(q)
        if r.device.type == "cuda":
            with torch.cuda.device(r.device):
                match = _look_cuda(self._state, r.keys, r.scale, query, keep)
        else:
            match = _look(self._state, r.keys, r.scale, query, keep)
        layout = expected(labels, match.cpu().numpy())
        return Observation(self.field, q, head, None, self._state.mean, None, layout, r.empty)

    def ask(self, question, *, erase=False):
        """Return a physical quotation. Call reply.spelling() for optional text."""
        return self.observe(question).answer(self._reader.attention, "runs", erase=erase)


@torch.inference_mode()
def open_page(reader: AlphabetReader, source) -> OpenPage:
    """Measure an entire image using the supplied reader. No prompt is needed."""
    if not isinstance(reader, AlphabetReader):
        raise TypeError("Use an AlphabetReader with a frozen feature camera")
    im = image(source)
    rects, spaces, states = reader._centers(im)
    # Store owned arrays. In particular, a slice should not keep a full
    # layer's activations or a large backing tensor alive.
    gaps = torch.tensor(spaces, dtype=torch.bool, device=reader.device)
    if len(states) >= MAX_CELLS:
        # Preserve the full optical field for inspection even if the shortest
        # possible question would exceed the language context.
        placeholder = torch.zeros(1, dtype=torch.long, device=reader.device)
        summary = reader._moments(states, gaps, placeholder, placeholder.bool(), False)[0][:3]
        state = None
    else:
        args = (
            reader.eye.key(states).to(reader.keys.dtype).contiguous(),
            reader.keys,
            reader.values,
            reader.scale,
            reader.space.slots,
            gaps,
            MIN_POSTERIOR,
        )
        if reader.device.type == "cuda":
            with torch.cuda.device(reader.device):
                summary, state = _measure_cuda(*args)
        else:
            summary, state = _measure(*args)
        summary = summary.cpu().numpy()
    if not np.isfinite(summary).all():
        raise ArithmeticError("Invalid optical summary")
    choice = summary[1].astype("i4")
    confidence = summary[2].copy()
    confidence[spaces] = 1
    rects = np.array(rects, copy=True)
    for a in (rects, choice, confidence):
        a.setflags(write=False)
    field = Field(im, rects, choice, confidence, reader.register)
    return OpenPage(field, reader, state)
