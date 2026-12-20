"""Predict the ink of a short answer from one prefix. No transcription required."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load

from radial.stream_folio import Glyph, Folio, png
from . import ink, lookback, reading, exchange, network, prompt


def center(pixels, valid):
    """Page-local mean and RMS, retaining only genuine merged visual positions."""
    count = valid.sum(1)[:, None, None]
    z = lookback.robust(pixels)
    m = valid[..., None]
    h = (z - (z * m).sum(1, keepdim=True) / count) * m
    scale = (
        (h.square().mean(-1, keepdim=True).sum(1, keepdim=True) / count)
        .clamp_min(1e-6)
        .sqrt()
    )
    return h / scale


class Head(nn.Module):
    def __init__(self, width=2048, features=64):
        super().__init__()
        self.query = nn.Linear(width, features, bias=False)
        self.key = nn.Linear(width, features, bias=False)

    def forward(self, queries, values, valid):
        """Several independent questions can share the very same page."""
        key = F.normalize(self.key(values), dim=-1, eps=1e-6)
        q = F.normalize(self.query(lookback.robust(queries)), dim=-1, eps=1e-6)
        cost = 16.0 * (q @ key.transpose(-1, -2))
        return F.log_softmax(cost.masked_fill(~valid[:, None, :], -torch.inf), dim=-1)


def grid(shape):
    t, h, w = shape
    if t != 1 or min(h, w) < 2 or h % 2 or w % 2:
        raise ValueError("Expected a still image grid")
    return h // 2, w // 2


def window(matrix):
    """Maximum mass among all admissible rectangles. Break exact ties in reading order."""
    a = np.asarray(matrix, dtype=np.float64)
    if (
        a.ndim != 2
        or not min(a.shape)
        or not np.isfinite(a).all()
        or a.min() < 0
        or abs(a.sum() - 1) > 2e-6
    ):
        raise ValueError("Invalid probability matrix")
    h, w = min(3, a.shape[0]), min(7, a.shape[1])
    blocks = np.lib.stride_tricks.sliding_window_view(a, (h, w))
    scores = blocks.sum(axis=(-2, -1))
    y, x = map(int, np.unravel_index(scores.argmax(), scores.shape))
    return (x, y, x + w, y + h), float(scores[y, x])


def bounds(size, dims, rect):
    rows, cols = dims
    w, h = size
    left, t, r, b = rect
    if not (0 <= left < r <= cols and 0 <= t < b <= rows and min(w, h) > 0):
        raise ValueError("Rectangle outside the page")
    return (
        left * w // cols,
        t * h // rows,
        (r * w + cols - 1) // cols,
        (b * h + rows - 1) // rows,
    )


@dataclass(frozen=True)
class Quote:
    page: Image.Image
    source: str
    weights: np.ndarray
    box: tuple
    mass: float

    @classmethod
    def make(cls, image, matrix):
        photo = image.convert("RGB")
        a = np.array(matrix, dtype="<f4", order="C", copy=True)
        rect, p = window(a)
        a.setflags(write=False)
        return cls(
            photo, ink.visual_hash(photo), a, bounds(photo.size, a.shape, rect), p
        )

    @property
    def glyphs(self):
        """The original crop. Its text does not need to exist in any alphabet."""
        if ink.visual_hash(self.page) != self.source:
            raise ValueError("Source changed")
        return reading.channel(Folio((Glyph.from_image(self.page.crop(self.box)),)))

    def save(self, folder):
        stream = self.glyphs
        files = {
            "answer.eqg": stream.assets()["glyphs.eqg"],
            "answer.png": png(self.page.crop(self.box)),
            "page.png": png(self.page),
            "weights.f32": self.weights.tobytes(),
        }
        data = dict(
            version="visual-quote/1",
            source=self.source,
            size=self.page.size,
            box=self.box,
            grid=self.weights.shape,
            format="float32_le",
            mass=self.mass,
            files={k: sha256(v).hexdigest() for k, v in files.items()},
        )
        exchange.save(folder, data, files)
        return data


def gather(prompt_states, requests):
    """The last prompt state and each first-image span. Exclude all padding."""
    if len(requests) != len(prompt_states) or not len(requests):
        raise ValueError("Missing prompts")
    pages = []
    endings = []
    for req, x in zip(requests, prompt_states, strict=True):
        a, b = lookback.span(req.ids, req.planes[0].length)
        if not b < len(req.ids) <= x.size(0):
            raise ValueError("Missing prompt end")
        pages.append(x[a:b])
        endings.append(x[len(req.ids) - 1])
    batch = nn.utils.rnn.pad_sequence(pages, batch_first=True)
    n = torch.tensor([len(p) for p in pages], device=batch.device)
    valid = torch.arange(batch.shape[1], device=batch.device)[None, :] < n[:, None]
    return torch.stack(endings).unsqueeze(1), center(batch, valid), valid


class Locator:
    """Reuse an open reader, with an optional early exit for original ink alone."""

    def __init__(self, reader, path, *, expected):
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Unexpected visual quotation weights")
        self.reader = reader
        self.head = Head()
        data = load(raw)
        if any(
            not v.isfinite().all() or v.dtype != torch.float32 for v in data.values()
        ):
            raise ValueError("Invalid projection")
        self.head.load_state_dict(data, strict=True)
        self.head.eval().requires_grad_(False).to(reader.model.trunk.device)
        self.pin = expected

    @torch.inference_mode()
    def locate(self, question, *, page, sight=False):
        """Run through the shared image encoder and the first 18 blocks only."""
        model = self.reader.model
        with model.lock:
            doc = self.reader.ingest(page, page=True)
            ask = self.reader.ingest(question)
            with model.stream(doc.visual(), reuse=False) as stream:
                text, typed = ask.question(model.proc.tokenizer, sight=sight)
                _, req, _ = stream.request(text, typed=typed)
                args, lengths, _ = prompt.batch(
                    model.trunk, [req], device=model.trunk.device
                )
                if lengths != [len(req.ids)]:
                    raise ValueError("Changed question length")
                x = network.encode(model.trunk, args)
                view = self.head(*gather(x, [req])).exp()[0, 0]
                return Quote.make(
                    stream.source.picture,
                    view.view(grid(req.planes[0].grid)).cpu().numpy(),
                )
