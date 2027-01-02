"""One question about a paired strip, with the ordinary writer and optional addresses."""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from equisymbol.marked_paragraphs import measure, sight
from equisymbol.paired_stream import PairedStrip
from .choice import choose


@contextmanager
def inspect(net, request, *, prefix_only=False):
    """Tap the prompt projections. A later single-step decode cannot replace them."""
    size = request.before + 1 if prefix_only else len(request.ids)
    observed = []
    device = net.output.device
    q = torch.tensor([[request.before, size - 1]], device=device)
    k = torch.tensor([request.sites], device=device)

    def observe(n, layer):
        def tap(module, args, raw):
            if raw.shape[1] == 1 and len(observed) == len(net.layers):
                return
            if n != len(observed) or raw.shape[:2] != (1, size):
                raise ValueError("Expected one complete, isolated question")
            observed.append(sight.extract(net, layer, raw, q, k))

        return tap

    handles = []
    try:
        for i, layer in enumerate(net.layers):
            handles.append(layer.qkv.register_forward_hook(observe(i, layer)))
        yield observed
        if not observed or len(observed) != len(net.layers):
            raise ValueError("Missing projection")
    finally:
        for hook in handles:
            hook.remove()


def collect(observed):
    values = torch.cat(observed, dim=-1)[0].float().cpu().numpy()
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite product")
    return values


@torch.inference_mode()
def prefix(net, request):
    """Strict control. No character of the question enters this measurement."""
    ids = torch.tensor([request.ids[: request.before + 1]], device=net.output.device)
    with inspect(net, request, prefix_only=True) as out:
        net.hidden(ids)
    a, b = collect(out)
    if not np.array_equal(a, b):
        raise ArithmeticError("Repeated query changed")
    return a


def direct(source, positions, decision):
    j = decision["index"]
    if j is None or not 0 <= j < len(positions):
        raise ValueError("Expected an address")
    k = positions[j]
    packet = measure.return_glyph(source, positions, j)
    return dict(
        packet=packet,
        quote=packet,
        text="\ufffc",
        glyphs=1,
        interval=[k, k + 1],
        status="answer",
        stop="single_selection",
    )


@dataclass
class Observation:
    frame: object
    writer: dict
    request: sight.Request | None
    products: np.ndarray | None
    reason: str | None

    def decide(self, weights, kind="change", strict=None):
        if self.request is None:
            return choose([])
        contrast = self.products
        if strict is not None:
            if kind != "before" or strict.shape != contrast[0].shape:
                raise ValueError(
                    "Only the before control may use an independent prefix"
                )
            contrast = np.stack([strict, strict])
        return weights.decision(contrast, kind)

    def result(self, page, positions, decision):
        if decision["index"] is None:
            return self.writer
        if self.request is None or len(positions) != len(self.request.sites):
            raise ValueError("Missing illustration")
        return direct(page, positions, decision)


@torch.inference_mode()
def answer(pen, page, question, positions):
    if not isinstance(page, PairedStrip) or not isinstance(question, PairedStrip):
        raise TypeError("Supply an actual page and a question in paired glyphs")
    frame = pen.see(page.eqr, question.eqr)
    try:
        request = sight.Request.from_packet(pen.book, page, question, positions)
    except sight.Outside as err:
        return Observation(frame, pen.batch([frame])[0], None, None, str(err))
    if request.ids != frame.example.line:
        raise ValueError("Writers need a common prompt")
    with inspect(pen.net, request) as out:
        raw = pen.batch([frame])[0]
    return Observation(frame, raw, request, collect(out), None)
