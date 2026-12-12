"""From the pixels of a question to original marks on a single illustrated column.

A cropped, ordered question predicts temporal vectors. Every addressable row
has a key supplied by its *neighboring printed pixels*. No list of scripts,
stage names or query phrases is available to this module.
"""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from safetensors.torch import load as loads
import torch
from torch import nn
from torch.nn import functional as F

from .stream_atlas import Keys
from .stream_book_camera import Plate
from .stream_caption import grayscale, neighbor_box, thumbnail
from .stream_field import walsh
from .stream_folio import Folio
from .stream_symbols import CAP


D = 48
SIZE = 16
PARAMS = ("ink", "lookup", "product")


def patch(pic: Image.Image):
    """A continuous ink plane. All rows take the same path regardless of script."""
    gray = np.asarray(grayscale(pic))
    lo = float(gray.min())
    hi = float(gray.max())
    if hi - lo < 10:
        return np.zeros((SIZE, SIZE), np.float32)
    ink = np.clip((hi - gray.astype("f4")) / (hi - lo), 0, 1)
    frame = np.concatenate((ink[0], ink[-1], ink[:, 0], ink[:, -1]))
    if np.median(frame) > 0.67:
        ink = 1 - ink
    x, y, w, h = cv2.boundingRect((ink > 0.23).astype(np.uint8))
    if not w or not h:
        return np.zeros((SIZE, SIZE), np.float32)
    ratio = (SIZE - 2) / max(h, w)
    a = max(1, round(w * ratio))
    b = max(1, round(h * ratio))
    i, j = (SIZE - b) // 2, (SIZE - a) // 2
    out = np.zeros((SIZE, SIZE), np.float32)
    out[i : i + b, j : j + a] = cv2.resize(
        ink[y : y + h, x : x + w],
        (a, b),
        interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR,
    )
    return out


def strokes(cells: Folio):
    if not 0 < len(cells) <= CAP:
        raise ValueError("Use a short visible question")
    # Only ink participates. Geometry, OCR metadata and byte IDs are unavailable.
    return torch.from_numpy(np.stack([patch(g.original()) for g in cells.cells]))


def word_ids(sequence, letters):
    if not 0 < len(sequence) <= CAP:
        raise ValueError("Use a short question")
    return torch.tensor([letters.get(c, 0) for c in sequence], dtype=torch.long)


class Product(nn.Module):
    """A separable input embedding on a square Walsh grid."""

    def __init__(self, words: int):
        super().__init__()
        self.n = 1 << max(1, ((words - 1).bit_length() + 1) // 2)
        self.left = nn.Parameter(torch.randn(self.n, D))
        self.right = nn.Parameter(torch.randn(self.n, D))

    def rows(self):
        # Apply H to columns of the trainable maps. H is symmetric.
        return walsh(self.left.T).T, walsh(self.right.T).T

    def forward(self, ids):
        a, b = self.rows()
        return F.embedding(ids // self.n, a) * F.embedding(ids % self.n, b)


class Block(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.body = nn.Conv1d(D, D, 5, padding=2 * dilation, dilation=dilation)
        self.apply_out = nn.Linear(D, D)

    def forward(self, x, mask):
        y = self.norm(x) * mask
        y = self.body(y.transpose(1, 2)).transpose(1, 2)
        return x + self.apply_out(F.gelu(y))


class Question(nn.Module):
    def __init__(self, mode: str, dim: int, words=0):
        super().__init__()
        if mode not in PARAMS or not 1 <= dim <= 512 or (mode != "ink" and not 2 <= words <= 65536):
            raise ValueError("Invalid query configuration")
        self.mode = mode
        self.words = words
        self.dim = dim
        self.initial = (
            nn.Linear(SIZE**2, D)
            if mode == "ink"
            else nn.Embedding(words, D)
            if mode == "lookup"
            else Product(words)
        )
        self.scale = nn.LayerNorm(D)
        self.blocks = nn.ModuleList(Block(d) for d in (1, 2, 4))
        self.final = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, dim + 2))
        with torch.no_grad():
            self.final[-1].bias[0] = 2.5

    def forward(self, question, lengths):
        f = question.flatten(2) if self.mode == "ink" else question
        x = self.scale(self.initial(f))
        valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        for block in self.blocks:
            x = block(x, valid[..., None].to(x.dtype))
        return self.final(x)


def actions(captions):
    """The only persistent actions are blank and whole column."""
    if (
        captions.ndim != 2
        or not 1 <= len(captions) <= 128
        or not captions.is_floating_point()
        or not torch.isfinite(captions).all()
    ):
        raise ValueError("Expected one finite descriptor per drawing")
    out = captions.new_zeros(len(captions) + 2, captions.shape[1] + 2)
    out[0, 0] = out[1, 1] = 1.0
    out[2:, 2:] = captions
    return out


@torch.inference_mode()
def visual_keys(caption_net, picture, rects):
    """Consume the optical head, with no class-to-name table."""
    if not 1 <= len(rects) <= 128:
        raise ValueError("Use one nonempty column")
    gray = grayscale(picture)
    patches = [thumbnail(gray, neighbor_box(*picture.size, r)) for r in rects]
    value = caption_net(torch.tensor(np.stack(patches)).unsqueeze(1)).softmax(-1)
    if len(value) != len(rects) or not torch.isfinite(value).all():
        raise ArithmeticError("Invalid key")
    return value


def events(frames):
    before = 0
    seq = []
    for a in frames:
        if a != 0 and a != before:
            seq.append(a)
        before = a
    return tuple(seq)


def resolve(program, ids, order=None):
    """Translate local positions to physical rectangles. Repetition is allowed."""
    ids = tuple(ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected distinct source addresses")
    order = ids if order is None else tuple(order)
    if sorted(order) != sorted(ids):
        raise ValueError("The candidate order must be a permutation")
    out = []
    for a in program:
        if not isinstance(a, int) or isinstance(a, bool) or not 1 <= a <= len(order) + 1:
            raise ValueError("Inactive drawing index")
        if a == 1:
            out.extend(ids)
        else:
            out.append(order[a - 2])
        if len(out) > CAP:
            raise ValueError("Oversized pointer response")
    return tuple(out)


@dataclass(frozen=True)
class Selection:
    source: Folio
    field: torch.Tensor
    scores: torch.Tensor
    path: tuple[int, ...]
    program: tuple[int, ...]
    indices: tuple[int, ...]
    visual: Folio
    bank: str
    words: bytes
    direct_delta: float | None
    same_path: bool | None

    def receipt(self):
        return dict(
            source=self.bank,
            path=self.path,
            program=self.program,
            indices=self.indices,
            count=len(self.visual),
            image=self.visual.fingerprint,
            words=hashlib.sha256(self.words).hexdigest(),
            field=hashlib.sha256(self.field.contiguous().cpu().numpy().tobytes()).hexdigest(),
            direct_max=self.direct_delta,
            parity=self.same_path,
        )


class Memory:
    """One dynamic visual output head, reusable across questions about a page."""

    def __init__(self, source: Folio, indices, descriptors, *, order=None):
        self.source = source
        self.indices = tuple(indices)
        if any(
            not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(source)
            for i in self.indices
        ):
            raise ValueError("Address outside source")
        self.order = self.indices if order is None else tuple(order)
        if len(self.order) != len(descriptors):
            raise ValueError("Missing column key")
        resolve((), self.indices, self.order)
        self.raw = actions(descriptors).detach().cpu().double()
        self.keys = Keys(self.raw)

    def select(self, signals, edit=None):
        f, scores = self.keys.predict(signals, edit)
        path = tuple(scores.argmax(-1).tolist())
        delta = same = None
        if edit is None:
            direct = signals.detach().cpu().double() @ self.raw.T
            delta = float((direct - scores).abs().max())
            same = tuple(direct.argmax(-1).tolist()) == path
        program = events(path)
        indices = resolve(program, self.indices, self.order)
        bank, words = self.source.pointers(indices)
        visual, changed = self.source.dereference(bank, words)
        if any(changed) or visual.fingerprint != self.source.take(indices).fingerprint:
            raise RuntimeError("An address changed after selection")
        return Selection(
            self.source, f, scores, path, program, indices, visual, bank, words, delta, same
        )


class Pointer:
    def __init__(self, caption_net, net):
        if net.training or caption_net.training or net.mode != "ink":
            raise ValueError("Use frozen image models")
        self.caption_net = caption_net
        self.net = net

    @classmethod
    def load(cls, optics, path, dim, expected):
        raw = Path(path).read_bytes()
        if not expected or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Changed query weights")
        model = Question("ink", dim)
        model.load_state_dict(loads(raw), strict=True)
        return cls(optics.print_reader.caption.net, model.eval())

    def bind(self, plate: Plate):
        if not isinstance(plate, Plate) or not plate.group:
            return None
        keys = visual_keys(self.caption_net, plate.plane, [plate.marks[i].box for i in plate.group])
        return Memory(plate.folio, plate.group, keys)

    @torch.inference_mode()
    def signals(self, question: Folio):
        t = strokes(question)
        return self.net(t.unsqueeze(0), torch.tensor([len(t)]))[0]

    def __call__(self, page, question, *, edit=None):
        mem = self.bind(page)
        return None if mem is None else mem.select(self.signals(question), edit)
