"""All-class glyph retrieval with three residuals and two shared block families.

Atoms have shape [stage * 2 + block % 2, choice, coordinate]. The two
parities preserve a separate dictionary for neighboring blocks. Addresses
are stored in stage-major order, independently for every character.
"""

from __future__ import annotations
import json
from hashlib import sha256
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from .stream_packed_brush import (
    BLOCKS,
    D,
    FULL,
    WORDS,
    SCALE,
    Brush,
    PackedBrush,
    PackedGrid,
    PackedReader,
    signature,
)

STAGES = 3
GROUPS = 2
LENGTH = STAGES * BLOCKS
BOOKS = GROUPS * STAGES
FORMAT = "equisymbol-shared-ink/1"


def dictionary_ids(d):
    return torch.arange(BOOKS, device=d).reshape(STAGES, GROUPS).repeat(1, BLOCKS // GROUPS).flatten()


class SharedBrush(PackedBrush):
    def __init__(self, body, addresses, atoms):
        nn.Module.__init__(self)
        if not isinstance(body, Brush) or body.width != FULL:
            raise ValueError("expected a full camera")
        if addresses.shape != (len(body.names), LENGTH) or addresses.dtype != torch.uint8:
            raise ValueError("invalid three-stage addresses")
        if (
            atoms.shape != (BOOKS, WORDS, D)
            or atoms.dtype != torch.float32
            or not atoms.isfinite().all()
            or atoms.device != addresses.device
        ):
            raise ValueError("invalid shared centroids")
        self.width = FULL
        self.stem, self.feature = body.stem, body.feature
        self.style, self.scale = body.style, body.scale
        self.atoms = nn.Parameter(atoms.detach().contiguous())
        self.register_buffer("names", addresses.detach().contiguous())
        # Device moves with the training body, and no deterministic constants go in the checkpoint.
        self.register_buffer("_order", dictionary_ids(addresses.device), persistent=False)

    def rows(self, slice_=slice(None), *, double=False):
        keys = self.names[slice_]
        if keys.ndim != 2 or not len(keys):
            raise ValueError("request at least one complete row")
        blocks = self.atoms[self._order, keys.long()]
        if double:
            blocks = blocks.double()
        a, b, c = blocks.split(BLOCKS, dim=1)
        return (a + b + c).flatten(1)


@torch.inference_mode(False)
def restore(path, classes):
    if not isinstance(classes, int) or isinstance(classes, bool) or not 2 <= classes <= 65536:
        raise ValueError("invalid alphabet")
    data = load_file(str(path))
    model = SharedBrush(Brush(classes), data["names"], data["atoms"])
    expected = model.state_dict()
    if data.keys() != expected.keys() or any(
        p.shape != expected[k].shape or p.dtype != expected[k].dtype or not p.isfinite().all()
        for k, p in data.items()
    ):
        raise ValueError("incompatible state")
    model.load_state_dict(data, strict=True)
    return model


class SharedGrid(PackedGrid):
    """Direct addition in score space. No expanded class matrix at serving time."""

    def __init__(self, model):
        if not isinstance(model, SharedBrush):
            raise ValueError("shared model required")
        super().__init__(model)

    @torch.no_grad()
    def linear(self, z):
        if z.ndim != 2 or z.size(1) != FULL or not 0 < len(z) <= 128 or not torch.isfinite(z).all():
            raise ValueError("expected 1 to 128 visual features")
        if self.version != signature(self.model):
            raise ValueError("changed classifier")
        v = F.normalize(z.detach().cpu().double(), dim=1).reshape(-1, BLOCKS, D)
        atoms = (
            self.model.atoms.double()
            .index_select(0, self.model._order)
            .reshape(STAGES, BLOCKS, WORDS, D)
        )
        dots = torch.einsum("nbd,kbwd->kbnw", v, atoms).reshape(LENGTH, len(v), WORDS)
        out = v.new_zeros((len(v), self.count))
        for j, row in enumerate(dots):
            out.add_(row.index_select(1, self.model.names[:, j].long()))
        return out.mul_(self.inverse).mul_(SCALE)


class SharedReader(PackedReader):
    """Exchangeable physical glyphs with a separately calibrated optional reading."""

    def __init__(self, model, letters, threshold):
        if not isinstance(model, SharedBrush):
            raise ValueError("shared state required")
        super().__init__(model, letters, threshold)
        self.grid = SharedGrid(model)

    @classmethod
    def load(cls, path, expected):
        p = Path(path)
        raw = p.read_bytes()
        if not expected or sha256(raw).hexdigest() != expected:
            raise ValueError("wrong profile")
        spec = json.loads(raw)
        if spec["format"] != FORMAT or spec["width"] != FULL:
            raise ValueError("wrong shared format")
        for k in ("names.json", "encoder.safetensors"):
            if sha256((p.parent / k).read_bytes()).hexdigest() != spec["files"][k]:
                raise ValueError("damaged profile")
        letters = json.loads((p.parent / "names.json").read_bytes())
        net = restore(p.parent / "encoder.safetensors", spec["classes"])
        return cls(net.requires_grad_(False).eval(), letters, spec["threshold"])
