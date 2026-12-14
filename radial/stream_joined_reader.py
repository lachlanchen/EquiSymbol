"""Jointly interpret a raster and its neighbours. The selected cells remain verbatim."""

from __future__ import annotations
import numpy as np
import torch
from . import stream_passage_pointer as pointer, stream_pointer_vision as sight
from .stream_image_pointer import Page
from .stream_joined_ink import Fusion, OBSERVED, LENGTH, observe
from .stream_script_ink import Ink
from .stream_script_vote import optical

INDEX = sight.INDEX


@torch.inference_mode()
def estimate(reader, vectors, images, sections, *, budget=3072):
    """Conserve all visual positions and restart context at each field boundary.

    Same complete alphabet and decision as OpticalReader.project. Avoid converting
    every intermediate character hypothesis to a Python object while training.
    """
    if not LENGTH <= budget <= 3072 or not sections or not len(images):
        raise ValueError("Unsupported reading chunk")
    if (
        min(sections) <= 0
        or sum(sections) != len(images)
        or min(images) <= 0
        or max(images) >= len(vectors)
    ):
        raise ValueError("Invalid cell address")
    if vectors.device != reader.eye.device or vectors.shape[1] != OBSERVED or vectors.ndim != 2:
        raise ValueError("Observation device or shape")
    out = np.empty((len(images),), INDEX)
    coefficients = np.empty((len(images), 2), np.float32)
    offset = 0
    blocks = []
    for length in sections:
        blocks.extend((offset + lo, min(LENGTH, length - lo)) for lo in range(0, length, LENGTH))
        offset += length
    blocks.sort(key=lambda b: -b[1])
    start = 0
    while start < len(blocks):
        width = blocks[start][1]
        part = blocks[start : start + budget // width]
        keys = np.zeros((len(part), width), np.int32)
        for i, (base, n) in enumerate(part):
            keys[i, :n] = images[base : base + n]
        index = torch.as_tensor(keys, device=vectors.device)
        values = vectors[index].float()
        record = []
        scores = reader.fusion(
            values, reader.directions, index != 0, suppress=reader.suppress, diagnose=record.append
        )
        gates = record[0].cpu().numpy()
        if not np.isfinite(gates).all():
            raise FloatingPointError("Invalid coefficient")
        value, best = scores.max(-1)
        norm = scores.logsumexp(-1)
        scores.scatter_(-1, best[..., None], -torch.inf)
        rival = scores.amax(-1)
        chosen = (
            torch.stack((best.float(), (value - norm).exp(), (rival - norm).exp()), -1).cpu().numpy()
        )
        if not np.isfinite(chosen).all():
            raise FloatingPointError("Invalid reading")
        for a, (base, n) in enumerate(part):
            target = out[base : base + n]
            coefficients[base : base + n] = gates[a, :n]
            for j, k in enumerate(INDEX.names):
                target[k] = chosen[a, :n, j]
        del scores
        start += len(part)
    return out, coefficients


class Reader(pointer.Reader):
    @torch.inference_mode()
    def observe(self, pairs, *, verify=False):
        if not 1 <= len(pairs) <= 32:
            raise ValueError("Need one to 32 requests")
        device = self.eye.device
        with self.lock:
            cells, index, sizes = pointer.table(pairs)
            bank = sight.ink_bank(self.eye, cells).to(device)
            tiles = optical(cells)
            extra = torch.cat(
                [
                    observe(self.ink, torch.as_tensor(tiles[i : i + 512], device=device))
                    for i in range(0, len(tiles), 512)
                ]
            )
            extended = torch.cat((bank, torch.nn.functional.pad(extra, (0, 0, 1, 0))), dim=1)
            votes, coefficients = estimate(self, extended, index, sizes)
            if self.emit is not None:
                self.emit(index, tiles, votes, coefficients)
            shape = (len(pairs), max(len(q) + len(p) for q, p in pairs))
            keys = np.zeros(shape, dtype=np.int32)
            layout = np.zeros((*shape, sight.AUX), dtype=np.uint8)
            readings = []
            start = 0
            for j, (q, p) in enumerate(pairs):
                n = len(q)
                m = n + len(p)
                here = index[start : start + m]
                pick = votes[start : start + m]
                text = sight.spell(self.eye.alphabet, pick)
                keys[j, :m] = here
                layout[j, :m] = sight.local(here, pick, text, n)
                readings.append((text[:n], text[n:]))
                start += m
            fields, windows, missing = pointer.maps(
                readings, self.arm, self.net, self.alphabet, shape, device, verify
            )
            page = Page(
                torch.from_numpy(keys).to(device),
                torch.from_numpy(layout).to(device),
                fields,
                torch.tensor(sizes, device=device).view(-1, 2),
            )
            return pointer.Measurement(page, bank, tuple(readings), windows, missing)


@torch.inference_mode()
def adapt(reader, ink, layer, *, suppress=False, emit=None):
    if (
        not isinstance(ink, Ink)
        or not isinstance(layer, Fusion)
        or ink.training
        or layer.training
        or len(reader.eye.alphabet) != ink.classes
        or ink.classes != layer.symbols
        or any(next(net.parameters()).device != reader.eye.device for net in (ink, layer))
    ):
        raise ValueError("Both sensors and the contextual reader must be frozen on one device")
    other = Reader(reader.joint, reader.eye, reader.layer, reader.net, reader.alphabet)
    other.fusion = layer
    other.suppress = bool(suppress)
    other.ink = ink
    other.directions = torch.cat((reader.eye.bank, ink.directions()), -1)
    other.emit = emit
    other.lock = reader.lock
    return other
