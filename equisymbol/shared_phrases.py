"""A question and the anonymous run lengths that it shares with a page."""

import numpy as np
import torch
from .context_weights import CLASSES, PAD, Condition

CAP = 30


def signs():
    """Row x is a nonconstant binary character with address x + 1."""
    return torch.tensor(
        [
            [1.0 if ((x + 1) & j).bit_count() % 2 == 0 else -1.0 for j in range(32)]
            for x in range(CAP + 1)
        ],
        dtype=torch.float32,
    )


def symbols(values):
    a = np.asarray(values)
    if (
        a.ndim != 1
        or a.size == 0
        or a.dtype.kind not in "ui"
        or a.min() < 0
        or a.max() > CLASSES
    ):
        raise ValueError("Expected a nonempty row of visual class indices")
    # A temporary packed alphabet, one code unit per address. No transcription.
    assert CLASSES < 0xD800
    return a.astype("<u2", copy=False).tobytes().decode("utf-16-le")


def matches(scene, ask):
    page = symbols(scene).replace("\x00", "\uffff")
    query = symbols(ask)
    length = 0
    result = []
    for i in range(len(query)):
        # A match at the previous mark certifies its suffix at this mark.
        length = max(0, length - 1)
        last = min(CAP, len(query) - i)
        while length < last and query[i : i + length + 1] in page:
            length += 1
        result.append(length)
    return result


class Policy(Condition):
    """The first channel always takes matched lengths. Use observe for raw class rows."""

    def __init__(self):
        super().__init__()
        self.register_buffer("signs", signs(), persistent=False)

    def relation(self, trace):
        valid = (trace != PAD).unsqueeze(-1)
        sizes = valid.sum(1).float().clamp_min(1)
        x = self.signs[trace.masked_fill(~valid[:, :, 0], 0)].masked_fill(~valid, 0)
        if self.training:
            x = x.masked_fill(
                (torch.rand(trace.shape, device=trace.device) < 0.01).unsqueeze(-1), 0
            )
        views = []
        for block in self.layers:
            x = block(x, valid)
            views.extend(
                (
                    x.sum(1, dtype=torch.float32) / sizes,
                    x.masked_fill(~valid, -torch.inf).amax(1).float(),
                )
            )
        return self.summary(torch.cat(views, 1)).float(), sizes.log()

    def forward(self, trace, query):
        if trace.shape != query.shape or query.ndim != 2 or query.shape[1] == 0:
            raise ValueError("Expected one match length per question position")
        a, lp = self.relation(trace)
        b, m = self.embed(query)
        return (
            self.select(torch.cat((a, b, a * b, (a - b).abs(), lp, m), 1))
            .squeeze(1)
            .float()
        )

    @torch.inference_mode()
    def observe(self, page, query):
        if self.training:
            raise ValueError("Call eval before reading")
        lengths = matches(page, query)
        pair = torch.tensor(
            [lengths, list(map(int, query))], device=self.signs.device, dtype=torch.long
        )
        return self(pair[:1], pair[1:]).item(), lengths
