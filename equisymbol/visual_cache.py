"""Compile a frozen eye on the reference printer. Recompute unknown marks from pixels.

Keep the per-query equality graph on the *original* input. Neither the cache
address nor a predicted name can define whether two input pictures are equal.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from struct import pack
import sys

import numpy as np
import torch
from safetensors import safe_open

from radial.stream_unlabelled_reader import Input, Page, SIDE, CAMERA_SHA, positions, table
from radial.ilm.paper import BookInput
from .context_reader import Reader, optical
from .optics import press
from .vision import VisualInput
from . import visual_features as vision


def identity(cell):
    return cell.width, cell.height, cell.rgba


def manifest(glyphs):
    digest = sha256(b"equisymbol visual measurements v1" + bytes.fromhex(CAMERA_SHA))
    digest.update(pack("<I", len(glyphs)))
    for g in glyphs:
        digest.update(pack("<II", g.width, g.height))
        digest.update(g.rgba)
    return digest.digest()


def encode(glyphs, table):
    """Write the original optical binary16 numbers and the thumbnail bytes."""
    if sys.byteorder != "little":
        raise ValueError("The table is stored little endian")
    rows = table.detach().cpu().contiguous()
    if (
        not len(glyphs)
        or rows.shape != (len(glyphs), 384)
        or rows.dtype != torch.float32
        or not rows.isfinite().all()
    ):
        raise ValueError("Supply one complete optical row per reference")
    high = rows[:, :128].half().contiguous()
    low = (rows[:, 128:] * 255).round().byte().contiguous()
    blob = manifest(glyphs) + high.numpy().tobytes() + low.numpy().tobytes()
    if not torch.equal(decode(glyphs, blob), rows):
        raise ValueError("Cannot reconstruct the input features exactly")
    return blob


def decode(glyphs, blob):
    n = len(glyphs)
    if sys.byteorder != "little" or not n or len(blob) != 32 + 512 * n or manifest(glyphs) != blob[:32]:
        raise ValueError("Different camera, reference pictures or format")
    hi = torch.from_numpy(np.frombuffer(blob, dtype="<f2", count=128 * n, offset=32).copy()).float()
    lo = torch.from_numpy(np.frombuffer(blob, dtype="u1", offset=32 + 256 * n).copy()).float()
    if not torch.isfinite(hi).all():
        raise ValueError("Invalid optical features")
    return torch.cat((hi.reshape(n, 128), lo.reshape(n, 256).div(255).half().float()), 1)


def references():
    return BookInput("trained").stream(" ").blind().cells + press().cells


@dataclass(frozen=True)
class Table:
    glyphs: tuple
    rows: torch.Tensor
    first: dict
    signature: str

    @classmethod
    def restore(cls, glyphs, blob, checksum):
        if sha256(blob).hexdigest() != checksum:
            raise ValueError("Wrong frozen visual table checksum")
        rows = decode(glyphs, blob)
        first = {}
        for i, g in enumerate(glyphs):
            j = first.setdefault(identity(g), i)
            if i != j and not torch.equal(rows[i], rows[j]):
                raise ValueError("Two different measurements for the same bitmap")
        return cls(tuple(glyphs), rows, first, checksum)

    def lookup(self, eye, cells):
        """Keep order, including repeated unknowns. Compare bytes even after a hash match."""
        if eye.training:
            raise ValueError("A trained, frozen eye is required")
        ids = [self.first.get(identity(g), -1) for g in cells]
        unknown = [i for i, j in enumerate(ids) if j < 0]
        result = self.rows.index_select(0, torch.as_tensor(ids, dtype=torch.long).clamp_min_(0))
        if unknown:
            result[unknown] = optical(eye, [cells[i] for i in unknown])
        return result, len(unknown)

    @torch.inference_mode()
    def space(self, reader):
        ids, classes = vision.group(self.rows.numpy())
        device = reader.device
        slots = torch.as_tensor(ids, device=device, dtype=torch.long)
        labels = torch.as_tensor(classes, device=device, dtype=torch.long)
        features = self.rows.to(device)
        distinct = features.index_select(0, slots)
        keys = vision.unit_keys(distinct[:, :128], reader.layer.encoder.optical(distinct))
        return vision.Space(self.glyphs, features, keys, slots, labels)

    def camera(self, reader, weights, pin):
        network = vision.restore(weights, pin, reader.device)
        with safe_open(weights, framework="np") as source:
            meta = source.metadata() or {}
        if meta.get("context") != reader.fit or meta.get("learning") not in vision.ARMS:
            raise ValueError("Line and context training differ")
        eye = vision.FeatureReader(network, self.space(reader), pin)
        eye.context, eye.learning = reader.fit, meta["learning"]
        return VisualInput(device=reader.device, weights=(Path(weights), pin), reader=eye, match=False)


def measurements(rows, ids, sizes, device):
    """Reconstruct the original visual field, with separate query and page lengths."""
    width = max(a + b for a, b in zip(sizes[::2], sizes[1::2], strict=True))
    keys = np.zeros((len(sizes) // 2, width), np.int32)
    marks = np.zeros((*keys.shape, SIDE), np.uint8)
    k = 0
    for j, (a, b) in enumerate(zip(sizes[::2], sizes[1::2], strict=True)):
        n = a + b
        values = ids[k : k + n]
        keys[j, :n] = values
        marks[j, :n] = positions(values, a)
        k += n
    page = Page(
        torch.as_tensor(keys, device=device),
        torch.as_tensor(marks, device=device),
        None,
        torch.as_tensor(sizes, device=device).view(-1, 2),
    )
    return Input(page, torch.cat([torch.zeros(1, 384), rows]).to(device))


class PreparedReader(Reader):
    def __init__(self, reader, fixed):
        super().__init__(reader.layer, reader.eye, reader.arm, reader.fit)
        self.fixed = fixed
        self.queries = self.pictures = self.new = 0

    @torch.inference_mode()
    def observe(self, pairs):
        if not 1 <= len(pairs) <= 32:
            raise ValueError("Use one through 32 question and passage pairs")
        cells, index, sizes = table(pairs)
        rows, count = self.fixed.lookup(self.eye, cells)
        self.queries += len(pairs)
        self.pictures += len(cells)
        self.new += count
        return measurements(rows, index, sizes, self.device)


def compile_reader(model, path, checksum, *, camera=None, accelerate=True):
    """Share one fixed measurement table with the uncut page encoder."""
    stored = Table.restore(references(), Path(path).read_bytes(), checksum)
    reader = PreparedReader(model.context, stored) if accelerate else model.context
    layer = model.layer if camera is None else stored.camera(reader, *camera)
    return type(model)(reader, model.writer, layer, model.device)
