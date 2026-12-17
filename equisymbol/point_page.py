"""CPU page reading when the language layers take the winning visual vector.

On these models the value contraction is dead work. Preserve the entire
normalization, including the order of every rescaling and the max tie rule.
Readers that use posterior means must retain their original implementation.
"""

from __future__ import annotations
import numpy as np
import torch
from PIL import Image

from radial.stream_folio import Folio
from . import page_flow, reading_session
from .open_page import _State
from .phrase_system import System
from .phrases import LIMIT, Page, View
from .uncertain_page import Field
from .visual_features import MAX_VECTORS, MIN_POSTERIOR


def reduce_keys(points, keys, scale, slots, gaps, threshold, block=1024):
    if points.device.type != "cpu" or not len(points) or not len(keys) or block < 1:
        raise ValueError("Expected CPU measurements and at least one reference")
    maximum = winner = denominator = None
    for first in range(0, len(keys), block):
        scores = (points @ keys[first : first + block].T).float() * scale
        peak, argmax = scores.max(-1)
        combined = peak if maximum is None else torch.maximum(maximum, peak)
        mass = (scores - combined[:, None]).exp().sum(-1)
        if maximum is None:
            winner, denominator = argmax, mass
        else:
            winner = torch.where(peak > maximum, argmax + first, winner)
            denominator = denominator * (maximum - combined).exp() + mass
        maximum = combined
    which = torch.where(gaps, 0, winner)
    confidence = torch.where(gaps, 1, denominator.reciprocal())
    member = slots.index_select(0, which)
    visible = torch.where(gaps | ((confidence >= threshold) & (member > 0)), member, -1)
    output = torch.stack((which.float(), visible.float(), confidence))
    return output, torch.stack((maximum, denominator))


@torch.inference_mode()
def open_cpu(model, source):
    photo = isinstance(source, Image.Image) or (
        isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
    )
    if not photo or model.device.type != "cpu":
        return System.open(model, source)
    raw = reading_session._frame_or_image(source)
    if isinstance(raw, Folio):
        return System.open(model, raw)
    image, gray, _ = page_flow.unpack(raw)
    boxes, spaces, states = model._located(gray) if gray is not None else model._centers(image)
    gaps = torch.as_tensor(spaces, dtype=torch.bool)
    blocks = []
    for first in range(0, len(states), MAX_VECTORS):
        keys = model.eye.key(states[first : first + MAX_VECTORS]).to(model.keys.dtype).contiguous()
        data, norm = reduce_keys(
            keys,
            model.keys,
            model.scale,
            model.space.slots,
            gaps[first : first + MAX_VECTORS],
            MIN_POSTERIOR,
        )
        blocks.append(data)
    if not blocks:
        raise ValueError("No visual positions")
    receipt = torch.cat(blocks, dim=1) if len(blocks) > 1 else blocks[0]
    cache = None
    if len(states) < LIMIT:
        assert len(blocks) == 1
        direct = model.embeddings.index_select(0, receipt[0].long())
        cache = _State(keys, gaps, norm, direct)
    output = receipt.numpy()
    if not np.isfinite(output).all():
        raise ArithmeticError("Nonfinite optical state")
    choices = output[1].astype("i4")
    probabilities = output[2].copy()
    probabilities[spaces] = 1
    for array in boxes, choices, probabilities:
        array.setflags(write=False)
    args = image, boxes, choices, probabilities, model.register
    field = Field(*args) if gray is None else page_flow.GrayField(*args, gray)
    return Page(model, "lines", None, View(reading_session.Layer(field), cache))


class PointSystem(System):
    """Keep the reader architecture, weights and editable evidence unchanged."""

    def open(self, source):
        return open_cpu(self, source)
