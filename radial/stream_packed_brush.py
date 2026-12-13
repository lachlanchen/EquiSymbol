"""Additive character keys with two byte addresses per eight visual coordinates.

Each input glyph survives as its own physical record. The learned
classifier is optional and only ever proposes a reading.
"""

from __future__ import annotations
import json
import math
from hashlib import sha256
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from .stream_brush import Brush, SCALE, WIDTHS
from .stream_brush_field import DeferredReader
from .stream_field import walsh
from .stream_factor_code import Factors

D = 8
BLOCKS = 16
DEPTH = 2
WORDS = 256
FULL = BLOCKS * D
BOOKS = BLOCKS * DEPTH
FORMAT = "equisymbol-additive-ink/1"


class PackedBrush(nn.Module):
    """The names buffer contains discrete addresses. Only atoms have gradients."""

    def __init__(self, body, addresses, atoms):
        super().__init__()
        if not isinstance(body, Brush) or body.width != FULL:
            raise ValueError("expected a full width camera")
        if addresses.shape != (len(body.names), BOOKS) or addresses.dtype != torch.uint8:
            raise ValueError("invalid addresses")
        if (
            atoms.shape != (BOOKS, WORDS, D)
            or atoms.dtype != torch.float32
            or not atoms.isfinite().all()
        ):
            raise ValueError("invalid dictionary")
        self.width = FULL
        self.stem = body.stem
        self.feature = body.feature
        self.scale = body.scale
        self.style = body.style
        self.atoms = nn.Parameter(atoms.detach().contiguous())
        self.register_buffer("names", addresses.detach().contiguous())

    features = Brush.features
    forward = Brush.forward

    def rows(self, slice_=slice(None), *, double=False):
        keys = self.names[slice_]
        if keys.ndim != 2 or not len(keys):
            raise ValueError("request at least one complete row")
        index = torch.arange(BOOKS, device=keys.device)
        vectors = self.atoms[index, keys.long()]
        if double:
            vectors = vectors.double()
        return (vectors[:, :BLOCKS] + vectors[:, BLOCKS:]).flatten(1)

    def logits(self, value, width=None):
        w = self.width if width is None else width
        if w not in WIDTHS:
            raise ValueError("invalid prefix width")
        return SCALE * F.linear(
            F.normalize(value[:, :w].float(), dim=1), F.normalize(self.rows()[:, :w].float(), dim=1)
        )


@torch.inference_mode(False)
def restore(path, classes):
    if not isinstance(classes, int) or isinstance(classes, bool) or not 2 <= classes <= 65536:
        raise ValueError("invalid alphabet")
    state = load_file(str(path))
    # Validate discrete vs continuous dtypes before load_state_dict can cast them.
    model = PackedBrush(Brush(classes), state["names"], state["atoms"])
    assert not any(k.startswith("names.") for k in state)
    expected = model.state_dict()
    if state.keys() != expected.keys() or any(
        v.shape != expected[k].shape or v.dtype != expected[k].dtype or not v.isfinite().all()
        for k, v in state.items()
    ):
        raise ValueError("incompatible camera")
    model.load_state_dict(state, strict=True)
    return model


def signature(model):
    return tuple((id(v), None if v.is_inference() else v._version) for v in (model.atoms, model.names))


class PackedGrid:
    """All scores via lookup and addition. Never keep a character by feature matrix."""

    @torch.no_grad()
    def __init__(self, model):
        if (
            not isinstance(model, PackedBrush)
            or model.training
            or any(p.requires_grad or p.device.type != "cpu" for p in model.parameters())
            or model.names.device.type != "cpu"
        ):
            raise ValueError("a frozen CPU reader is required")
        self.count = len(model.names)
        self.carrier = Factors(self.count)
        self.model = model
        norms = []
        for start in range(0, self.count, 512):
            norms.append(model.rows(slice(start, start + 512), double=True).norm(dim=-1))
        norm = torch.cat(norms)
        if not torch.isfinite(norm).all() or (norm < 1e-12).any():
            raise ValueError("empty character direction")
        self.inverse = norm.reciprocal()
        self.version = signature(model)

    @torch.no_grad()
    def linear(self, z):
        if z.ndim != 2 or z.shape[1] != FULL or not 0 < len(z) <= 128 or not torch.isfinite(z).all():
            raise ValueError("expected 1 to 128 visual feature vectors")
        if self.version != signature(self.model):
            raise ValueError("frozen classifier changed")
        v = F.normalize(z.detach().cpu().double(), dim=1).reshape(-1, BLOCKS, D)
        # score every atom exactly once per block and observation
        atoms = self.model.atoms.double().reshape(DEPTH, BLOCKS, WORDS, D)
        dots = torch.einsum("nbd,kbwd->kbnw", v, atoms).reshape(BOOKS, len(z), WORDS)
        out = torch.zeros((len(z), self.count), dtype=torch.float64)
        for j, row in enumerate(dots):
            out.add_(row.index_select(1, self.model.names[:, j].long()))
        return out.mul_(self.inverse).mul_(SCALE)

    def scores(self, z, edit=None):
        raw = self.linear(z)
        full = walsh(F.pad(raw, (0, self.carrier.extent - self.count)))
        if edit is not None:
            full = edit(full)
        if (
            not isinstance(full, torch.Tensor)
            or full.device.type != "cpu"
            or full.dtype != torch.float64
            or full.shape != (len(z), self.carrier.extent)
            or not torch.isfinite(full).all()
        ):
            raise ValueError("invalid visual field")
        result = walsh(full)[:, : self.count].contiguous()
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite scores")
        return result, full

    def code(self, address):
        if not isinstance(address, int) or isinstance(address, bool) or not 0 <= address < self.count:
            raise ValueError("unknown address")
        v = self.inverse.new_zeros(self.carrier.extent)
        v[address] = 1
        return walsh(v)


class PackedReader(DeferredReader):
    """Read through the usual camera and activations with a smaller class table."""

    def __init__(self, model, letters, threshold):
        if (
            len(letters) != len(model.names)
            or any(not isinstance(x, str) or len(x) != 1 for x in letters)
            or len(set(letters)) != len(letters)
        ):
            raise ValueError("invalid labels")
        if threshold is not None and (not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError("invalid threshold")
        self.letters = tuple(letters)
        self.model = model
        self.threshold = threshold
        self.grid = PackedGrid(model)

    @classmethod
    def load(cls, path, expected):
        file = Path(path)
        raw = file.read_bytes()
        if not expected or sha256(raw).hexdigest() != expected:
            raise ValueError("wrong camera")
        card = json.loads(raw)
        if card["format"] != FORMAT or card["width"] != FULL:
            raise ValueError("wrong additive format")
        for name in ("names.json", "encoder.safetensors"):
            if sha256((file.parent / name).read_bytes()).hexdigest() != card["files"][name]:
                raise ValueError("damaged camera file")
        letters = json.loads((file.parent / "names.json").read_bytes())
        model = restore(file.parent / "encoder.safetensors", card["classes"])
        return cls(model.requires_grad_(False).eval(), letters, card["threshold"])
