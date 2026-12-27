"""Image observation and geometry. Only the renderer needs a drawing table."""

from dataclasses import dataclass
import numpy as np
from PIL import Image
import torch
from . import retina


K = 5
FEATURES = 12
CHANNELS = 2 * K + FEATURES
LIMIT = retina.MAXIMUM
QUERY = 96


def descriptor(boxes, size, confidence):
    """Size, page location and changes at both ends of an observed mark."""
    w, h = size
    z = np.asarray(boxes, dtype=np.float32)
    if z.shape != (len(confidence), 4) or w < 1 or h < 1:
        raise ValueError("Bad geometry")
    if not len(z):
        return np.empty((0, FEATURES), np.float32)
    x, y, a, b = z.T
    a = np.maximum(a, 1.0)
    b = np.maximum(b, 1.0)
    axis = np.column_stack(
        (x / w, y / h, np.log(a / 16), np.log(b / 16), a / b - 1, confidence)
    )
    delta = np.diff(z[:, :2], axis=0)
    horizontal = (delta[:, 0] - (a[1:] + a[:-1]) / 2) / b[1:]
    vertical = delta[:, 1] / b[1:]
    row = (delta[:, 0] < -0.5 * a[1:]).astype(np.float32)
    link = np.column_stack((horizontal, vertical, row))
    vacancy = [np.zeros(3)]
    return np.clip(
        np.column_stack((axis, np.vstack((vacancy, link)), np.vstack((link, vacancy)))),
        -4,
        4,
    ).astype(np.float32)


def blank(n):
    sites = np.zeros((n, CHANNELS), np.float32)
    sites[:, :K] = -1
    sites[:, K] = 1.0
    return sites


def sharp(indices):
    sites = blank(len(indices))
    sites[:, 0] = indices
    return sites


def annotated(ids, boxes, size):
    sites = sharp(ids)
    sites[:, 2 * K :] = descriptor(boxes, size, np.ones(len(boxes), np.float32))
    return sites


def posterior(scores, idx, temperature):
    if not np.isfinite(scores).all() or temperature <= 0:
        raise ValueError("Invalid visual energies")
    sites = blank(len(scores))
    if len(scores):
        weights = np.exp((scores - scores.max(axis=1, keepdims=True)) / temperature)
        sites[:, :K] = idx
        sites[:, K : 2 * K] = weights / weights.sum(axis=1, keepdims=True)
    return sites


def luminance(picture):
    return np.asarray(picture.convert("L")).copy()


@dataclass
class View:
    size: tuple
    boxes: np.ndarray
    marks: np.ndarray
    before_limit: int

    @property
    def frames(self):
        return retina.frames(self.boxes, self.size)

    def cells(self, image, selection=None):
        if image.size != self.size:
            raise ValueError("Page size mismatch")
        boxes = self.boxes if selection is None else self.boxes[selection]
        return retina.pixels(image, boxes)


def flattened(cells):
    """Classify the delivered cells using no surrounding pixels or page."""
    counts = []
    sizes = []
    for tile in cells:
        w, h = tile.size
        if not 0 < max(tile.size) <= 256:
            raise ValueError("Unsupported crop dimensions")
        counts.append(luminance(tile).reshape(-1))
        sizes.append((w, h))
    if not counts:
        return np.zeros((0, 32, 32), np.float32)
    sz = np.asarray(sizes, dtype=np.int64)
    w, h = sz[:, 0:1], sz[:, 1:2]
    base = (w * h).cumsum(axis=0) - w * h

    def axis(n, span):
        offset = (np.arange(32, dtype=np.float32) + 0.5) / 32 - 0.5
        loc = np.maximum(0, np.minimum(n - 1, (n - 1) / 2 + offset * span))
        floor = loc.astype(np.int64)
        return floor, np.minimum(n - 1, floor + 1), (loc - floor).astype(np.float32)

    a, b, wx = axis(w, np.maximum(1.21 * w, 0.77 * h))
    u, v, wy = axis(h, 1.2 * h)
    data = np.concatenate(counts).astype(np.float32)

    def mix(j):
        y = (base + j * w)[:, :, None]
        lo = data[y + a[:, None, :]]
        return lo + (data[y + b[:, None, :]] - lo) * wx[:, None, :]

    lo = mix(u)
    return lo + (mix(v) - lo) * wy[:, :, None]


class Camera:
    def __init__(self, centres, fovea, threshold, temperature):
        self.centres = centres.eval()
        self.fovea = fovea.eval()
        self.threshold = float(threshold)
        self.temperature = float(temperature)
        self.device = fovea.bank.device

    @torch.inference_mode()
    def page(self, picture):
        x = torch.as_tensor(luminance(picture), device=self.device)
        seen = retina.locate(self.centres, x, self.threshold)
        picked = seen.ordered(self.threshold)
        scores, idx = retina.inspect(self.fovea, x, picked.xywh, top=K)
        marks = posterior(scores, idx, self.temperature)
        marks[:, 2 * K :] = descriptor(picked.xywh, picture.size, picked.confidence)
        return View(picture.size, picked.xywh, marks, len(seen.xywh))

    @torch.inference_mode()
    def cells(self, cells):
        """Each entry is a single independent mark including unencoded ink."""
        values = []
        for i in range(0, len(cells), 512):
            crops = flattened(cells[i : i + 512])
            z = self.fovea.logits(torch.as_tensor(crops, device=self.device))
            indices = z.argsort(dim=1, descending=True, stable=True)[:, :K]
            values.append(
                posterior(
                    z.gather(1, indices).cpu().numpy(),
                    indices.cpu().numpy(),
                    self.temperature,
                )
            )
        return np.concatenate(values) if values else blank(0)

    def ask(self, raw, shapes):
        """Raw is already binary photographed ink in a 32 by 32 frame."""
        if not raw or len(raw) % 128 or len(raw) > 128 * QUERY:
            raise ValueError("Expected 1 to 96 physical question marks")
        tiles = [raw[i : i + 128] for i in range(0, len(raw), 128)]
        result = blank(len(tiles))
        unfamiliar = []
        gaps = []
        for i, tile in enumerate(tiles):
            if tile in shapes:
                result[i, 0] = shapes[tile]
            elif any(tile):
                bitmap = np.unpackbits(np.frombuffer(tile, dtype=np.uint8)).reshape(
                    32, 32
                )
                gaps.append(i)
                unfamiliar.append(Image.fromarray(255 - 255 * bitmap))
        if gaps:
            result[gaps] = self.cells(unfamiliar)
        return result
