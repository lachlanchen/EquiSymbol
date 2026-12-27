"""Connect the visual reader, a bank of binary training pictures and local input ink."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from equisymbol.ink_span import answer
from . import model as m

CELL = 128
SIZE = 32


def units(raw):
    if len(raw) % CELL:
        raise ValueError("Incomplete 32 by 32 tile")
    return [raw[k : k + CELL] for k in range(0, len(raw), CELL)]


def pressure(x):
    """The exact black/white surface. Zero values in the packed bits mean paper."""
    if x.size != (32, 32):
        raise ValueError("Print a 32 by 32 cell")
    return np.packbits(np.asarray(x.convert("L")) < 128).tobytes()


def expand(raw):
    if len(raw) != CELL:
        raise ValueError("Use one cell")
    return Image.fromarray(
        255 - 255 * np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(32, 32)
    )


def digest(file, pin):
    h = hashlib.sha256()
    with open(file, "rb") as fd:
        for piece in iter(lambda: fd.read(1048576), b""):
            h.update(piece)
    if h.hexdigest() != pin:
        raise ValueError("Incorrect visual asset " + str(file))
    return Path(file)


@torch.no_grad()
def features(reader, tiles):
    """Infer the semantic direction of an unfamiliar bitmap with the learned eye."""
    if not len(tiles):
        return reader.language.directions[:0]
    dev = reader.language.marker.device
    result = []
    for i in range(0, len(tiles), 256):
        mat = np.unpackbits(tiles[i : i + 256], axis=-1).reshape(-1, 32, 32)
        batch = torch.from_numpy(mat * 255).to(dev)
        # A known, single cell has fixed centre and width. Pad the left and
        # right with white to prevent edge artefacts across unrelated cells.
        gray = torch.nn.functional.pad(batch, (16, 16))
        eye = reader.optical.eye
        _, queries = eye(gray)
        res = eye.read(queries[:, 8]) @ reader.language.directions
        blank = ~batch.bool().flatten(1).any(1)
        result.append(torch.where(blank[:, None], reader.language.marker[0], res))
    return torch.cat(result)


def places(table):
    if (
        not isinstance(table, np.ndarray)
        or table.ndim != 2
        or table.shape[1] != CELL
        or table.dtype != np.uint8
    ):
        raise ValueError("Use packed bit images")
    keys = list(map(bytes, table))
    if keys != sorted(set(keys)):
        raise ValueError("Inconsistent basis")
    return {tile: k + 1 for k, tile in enumerate(keys)}


def missing(table, columns):
    active = np.ones(len(table) + 1, dtype=bool)
    active[0] = False
    active[columns] = False
    return np.flatnonzero(active)


@torch.no_grad()
def merge(reader, table, columns, new):
    """The fixed 1-bit view can identify classes distinct on two 8-bit views."""
    if (
        min(columns) < 1
        or max(columns) > len(table)
        or len(columns) != len(reader.language.directions)
    ):
        raise ValueError("Invalid visual anchor list")
    locations = torch.from_numpy(np.asarray(columns, dtype=np.int64))
    anchors = reader.language.directions.cpu()
    combined = anchors.new_zeros((len(table) + 1, anchors.shape[-1]))
    combined.index_add_(0, locations, anchors)
    combined.div_(
        torch.bincount(locations, minlength=len(combined)).clamp_min(1)[:, None]
    )
    combined[torch.from_numpy(missing(table, columns))] = new.cpu()
    if not torch.isfinite(combined).all() or not (combined[1:].norm(dim=1) > 0).all():
        raise ValueError("Non-finite or unassigned visual anchors")
    return combined.to(reader.language.marker.device)


def inputs(rows, device):
    """Pack pairs of independent pictured fields, supplying no answer."""
    shape = [(len(p), len(q)) for p, q in rows]
    if not shape or any(u + v > 509 or u < 1 or v < 1 for u, v in shape):
        raise ValueError("Use two nonempty fields with at most 509 marks in total")
    total = np.array([u + v + 3 for u, v in shape], dtype=np.int64)
    query = np.array([v for u, v in shape], dtype=np.int64)
    src = np.zeros((len(rows), int(total.max() + 7) // 8 * 8), np.int64)
    for i, (p, q) in enumerate(rows):
        if min(p) <= 0 or min(q) <= 0:
            raise ValueError("A visible mark cannot be a separator")
        src[i, 1 : 1 + len(q)] = q
        src[i, 2 + len(q) : 2 + len(q) + len(p)] = p
    return tuple(torch.from_numpy(t).to(device) for t in (src, total, query))


def unpack(trajectory, limit=m.LIMIT):
    """Include the final stop decision or the first refused continuation."""
    if (
        not torch.isfinite(trajectory).all()
        or (trajectory[..., 6] - 1).abs().max() > 2e-5
    ):
        raise ArithmeticError("Invalid predictive mass")
    results = []
    for row in trajectory.tolist():
        marks = []
        stop = None
        trace = []
        for i, (glyph, route, source, mass, witness, drawn, total, gate) in enumerate(
            row
        ):
            trace.append(
                (int(glyph), int(route), int(source), mass, witness, drawn, total, gate)
            )
            if glyph == 0:
                stop = "eos"
                break
            if i == limit:
                stop = "cap"
                break
            marks.append(int(glyph))
        if not stop:
            raise ArithmeticError("A trajectory ended without a decision")
        results.append(dict(stop=stop, length=len(marks), marks=marks, trace=trace))
    return results


@dataclass
class Room:
    reader: answer.Model
    table: np.ndarray
    basis: torch.Tensor
    lookup: dict

    @classmethod
    def make(cls, reader, table, columns, new):
        return cls(reader, table, merge(reader, table, columns, new), places(table))

    @property
    def device(self):
        return self.basis.device

    def writer(self, arm, path, pin):
        with torch.device("meta"):
            writer = m.Writer(len(self.basis), arm)
        writer.load_state_dict(answer.load(path, pin), assign=True, strict=True)
        return writer.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def extend(self, entries):
        """Extend input-only addresses in first-appearance order, with no new parameters."""
        novel = {}

        def encode(raw):
            result = []
            for tile in units(raw):
                i = self.lookup.get(tile)
                if i is None:
                    i = novel.setdefault(tile, len(self.basis) + len(novel))
                result.append(i)
            return result

        ids = [(encode(p), encode(q)) for p, q in entries]
        more = list(novel)
        z = self.basis
        if novel:
            extra = np.frombuffer(b"".join(more), np.uint8).reshape(-1, CELL)
            z = torch.cat([z, features(self.reader, extra)])
        return ids, z, more

    def tile(self, identity, more):
        if identity < 1:
            raise ValueError("Stop is not a picture")
        return (
            bytes(self.table[identity - 1])
            if identity < len(self.basis)
            else more[identity - len(self.basis)]
        )

    @torch.inference_mode()
    def run(self, writer, cases, limit=m.LIMIT):
        ids, basis, extra = self.extend(cases)
        x, lengths, counts = inputs(ids, self.device)
        encoded = m.features(self.reader.language, basis, x, lengths, counts)
        traces = writer.generate(basis, x, encoded, limit=limit)
        for out in unpack(traces, limit):
            yield out, b"".join(self.tile(i, extra) for i in out["marks"])
