"""Keep optical keys, winner embeddings and the exact query normalizer on one CPU.

The geometry reader scores candidate phrases using a point embedding and a soft
probability of matching each question mark. Dropping the expected value is valid
only for this interface. Keep the soft evidence and the actual pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image
import torch

from radial.stream_folio import Folio
from . import phrases, quote_or_silence as s
from .visual_features import MAX_VECTORS, MIN_POSTERIOR


@dataclass(frozen=True)
class PointState:
    keys: torch.Tensor
    gaps: torch.Tensor
    norm: torch.Tensor
    points: torch.Tensor

    @property
    def mean(self):
        # Compatibility with phrases.Page. The feature passed on by the
        # original open_page routine is also a winner embedding, not a mean.
        return self.points

    def bytes(self):
        return sum(
            t.untyped_storage().nbytes()
            for t in (self.keys, self.gaps, self.norm, self.points)
        )


def partition(x, keys, table, scale, slots, gaps, threshold, block=1024):
    """Match the original row reduction including first-address ties."""
    if (
        x.device.type != "cpu"
        or x.dtype != torch.float32
        or keys.dtype != x.dtype
        or not 0 < len(x) <= MAX_VECTORS
        or len(gaps) != len(x)
        or not len(keys)
        or len(keys) != len(slots)
        or len(keys) != len(table)
        or block < 1
        or torch.is_autocast_enabled("cpu")
    ):
        raise ValueError(
            "Expected one CPU page in the registered floating-point layout"
        )
    high = best = total = None
    for first in range(0, len(keys), block):
        scores = (x @ keys[first : first + block].T).float() * scale
        peak, idx = scores.max(-1)
        idx += first
        new = peak if high is None else torch.maximum(high, peak)
        normal = (scores - new[:, None]).exp().sum(-1)
        if high is None:
            best, total = idx, normal
        else:
            total = total * (high - new).exp() + normal
            best = torch.where(peak > high, idx, best)
        high = new
    which = torch.where(gaps, 0, best)
    confidence = torch.where(gaps, 1, total.reciprocal())
    member = slots.index_select(0, which)
    choice = torch.where(gaps | ((confidence >= threshold) & (member > 0)), member, -1)
    numerical = torch.stack((high, total))
    if not torch.isfinite(numerical).all() or not (total >= 1).all():
        raise ArithmeticError("Invalid optical partition")
    summary = torch.stack((which.float(), choice.float(), confidence))
    return summary, PointState(x, gaps, numerical, table.index_select(0, which))


@torch.inference_mode()
def open_page(system, source):
    """Retain a short complete page, including uncropped RGB or grayscale images."""
    if (
        not isinstance(system, s.System)
        or system.device.type != "cpu"
        or not system.sparse
    ):
        raise TypeError("Requires the CPU geometry reader")
    photo = isinstance(source, Image.Image) or (
        isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
    )
    if not photo:
        return system.open(source)
    raw = phrases.session._frame_or_image(source)
    if isinstance(raw, Folio):
        return system.open(raw)
    im, plane, _ = phrases.page_flow.unpack(raw)
    boxes, spaces, states = (
        system._located(plane) if plane is not None else system._centers(im)
    )
    if not 0 < len(states) < phrases.LIMIT:
        raise ValueError("Page leaves no room for the question in the 960-mark window")
    summary, retained = partition(
        system.eye.key(states).to(system.keys.dtype).contiguous(),
        system.keys,
        system.embeddings,
        system.scale,
        system.space.slots,
        torch.as_tensor(spaces, dtype=torch.bool),
        MIN_POSTERIOR,
    )
    data = summary.numpy()
    choice = data[1].astype("i4")
    conf = data[2].copy()
    for x in (boxes, choice, conf):
        x.setflags(write=False)
    args = (im, boxes, choice, conf, system.register)
    base = (
        phrases.Field(*args)
        if plane is None
        else phrases.page_flow.GrayField(*args, plane)
    )
    view = phrases.View(phrases.session.Layer(base), retained)
    return phrases.Page(system, "lines", None, view)


class Sheet:
    """Serial reads. The picture and the model must stay fixed for the life of the sheet."""

    def __init__(self, reader, source):
        self.decision = reader if isinstance(reader, s.Reader) else None
        self.model = self.decision.model if self.decision is not None else reader
        self.page = open_page(self.model, source)

    @torch.inference_mode()
    def read(self, question):
        proposal = self.page.observe(question).answer(self.model.attention)
        if self.decision is None:
            return proposal
        score = self.decision.execution.take()["reader"]
        cutoff = self.decision.cutoff
        return s.Verdict(proposal, s.publish(score, cutoff), score, cutoff)
