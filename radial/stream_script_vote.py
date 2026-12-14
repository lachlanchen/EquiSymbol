"""An image-only vote inside the passage pointer. The cells never change."""

from __future__ import annotations
import numpy as np
import torch
from . import stream_passage_pointer as pointer, stream_pointer_vision as sight
from .stream_image_pointer import Page
from .stream_reading_pixels import glyph_views, coarse
from .stream_script_ink import Ink, images, trust

DETAIL = np.dtype(
    [("name", "<u2"), ("confidence", "<f4"), ("second", "<f4"), ("origins", "<f4", 3), ("replace", "?")]
)


def optical(cells):
    if not cells:
        raise ValueError("Provide a nonempty set of images")
    both = np.asarray([glyph_views(c) for c in cells])
    return np.concatenate(
        (coarse(both[:, 0]).reshape(len(cells), 256), both[:, 1].reshape(len(cells), -1)), 1
    )


@torch.inference_mode()
def observations(net, cell_views, device):
    rows = np.empty(len(cell_views), DETAIL)
    for start in range(0, len(rows), 512):
        pixels = torch.as_tensor(cell_views[start : start + 512], device=device)
        out = rows[start : start + len(pixels)]
        logits, origin = net(images(pixels))
        prob = logits.float().softmax(-1)
        style = origin.float().softmax(-1)
        confidence, index = prob.max(-1)
        prob.scatter_(1, index[:, None], -1)
        second = prob.amax(-1)
        sure = trust(confidence, style)
        out["name"] = index.cpu().numpy()
        out["confidence"] = confidence.cpu().numpy()
        out["second"] = second.cpu().numpy()
        out["origins"] = style.cpu().numpy()
        out["replace"] = sure.cpu().numpy()
    if not (np.isfinite(rows["confidence"]).all() and np.isfinite(rows["origins"]).all()):
        raise ValueError("Non-finite optical vote")
    return rows


def merge(index, before, rows):
    """Lift one vote per raster to every occurrence, including repeated spellings."""
    if not len(index) or index.min() < 1 or index.max() > len(rows) or len(index) != len(before):
        raise ValueError("Invalid occurrence addresses")
    guesses = rows[index - 1]
    result = before.copy()
    take = guesses["replace"]
    for k, v in zip(sight.INDEX.names, ("name", "confidence", "second")):
        result[k][take] = guesses[v][take]
    return result


class Reader(pointer.Reader):
    @torch.inference_mode()
    def observe(self, pairs, *, verify=False):
        if not 1 <= len(pairs) <= 32:
            raise ValueError("Need one to 32 requests")
        device = self.eye.device
        with self.lock:
            cells, index, sizes = pointer.table(pairs)
            bank = sight.ink_bank(self.eye, cells).to(device)
            raw = sight.estimate(self.eye, bank, index, sizes)
            tiles = optical(cells)
            signal = observations(self.ink, tiles, device)
            votes = merge(index, raw, signal)
            if self.emit is not None:
                self.emit(index, tiles, raw, signal)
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


def adapt(reader, ink, emit=None):
    if (
        not isinstance(ink, Ink)
        or ink.training
        or len(reader.eye.alphabet) != ink.classes
        or next(ink.parameters()).device != reader.eye.device
    ):
        raise ValueError("Attach the terminal script encoder on the same device")
    other = Reader(reader.joint, reader.eye, reader.layer, reader.net, reader.alphabet)
    other.ink = ink
    other.emit = emit
    other.lock = reader.lock
    return other
