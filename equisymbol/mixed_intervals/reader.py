"""Answer a question from the original page, preserving both planes of the stream."""

from dataclasses import asdict
import numpy as np
import torch
from . import edges, sight


def choose(values, bias):
    values = torch.as_tensor(values, device="cpu", dtype=torch.float32)
    bias = torch.as_tensor(bias, device="cpu", dtype=torch.float32)
    n = len(values)
    if (
        bias.shape != (edges.WINDOW,)
        or not torch.isfinite(values).all()
        or not torch.isfinite(bias).all()
    ):
        raise ArithmeticError("Invalid interval weights")
    field = edges.band(values[None], torch.tensor([n]), bias)[0]
    result = edges.read(field)
    if result.count != edges.count(n):
        raise ArithmeticError("Incomplete interval grid")
    return result


@torch.inference_mode()
def answer(pen, layer, source, question, *, audit=False):
    """Pass a question packet, or None for the precise question-blind control.

    The returned packet is the actual slice, in logical reading order.
    Its start is inclusive and its stop is exclusive. No extra glyph or
    end marker is emitted at either edge.
    """
    if layer.training:
        raise ValueError("Use the frozen interval layer")
    book = pen.book
    query = sight.Query.open(book, source, question)
    z, x, j = sight.observe(pen.net, book, [query], verify=audit)[0]
    device = layer.bias.device
    # The optical recorder stores run addresses in 16 bits. Match fit.pack
    # before indexing the expanded run features at individual glyphs.
    inp = [torch.as_tensor(a, device=device).unsqueeze(0) for a in (z, x)]
    indices = torch.as_tensor(j, device=device, dtype=torch.long).unsqueeze(0)
    values, bias = layer(*inp, indices, torch.tensor([len(j)], device=device))
    endpoints = values[0].float().cpu().contiguous().numpy()
    result = choose(endpoints, bias.cpu())
    response, text = sight.render(book, source, result)
    return dict(
        packet=response,
        text=text,
        interval=asdict(result),
        stop="interval",
        steps=len(query.ids),
        runs=len(z),
        page_marks=len(x),
        components=np.ascontiguousarray(endpoints, dtype="<f4").tobytes(),
    )


class IntervalReader:
    """Attach to an already restored visual pen, without duplicating its language model."""

    def __init__(self, pen, layer):
        self.pen = pen
        self.layer = layer.eval()

    def read(self, page, question):
        if not question:
            raise ValueError("Provide a question in glyphs")
        return answer(self.pen, self.layer, page, question)
