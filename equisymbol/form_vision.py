"""A page may carry any number of pictured fields. Keep original coordinates."""

from __future__ import annotations
from dataclasses import dataclass

import cv2
from PIL import Image
import numpy as np

from . import form_queries as q


def single_channel(page):
    if page.mode != "L":
        page = page.convert("L")
    return 255 - np.asarray(page)


def strip(ink):
    if ink.ndim != 2 or ink.dtype != np.uint8 or ink.size == 0:
        raise ValueError("A nonempty ink strip is required")
    small = cv2.resize(
        ink,
        (q.WIDTH, q.HEIGHT),
        interpolation=cv2.INTER_AREA if ink.shape[1] > q.WIDTH else cv2.INTER_LINEAR,
    )
    return small


def query(page):
    return strip(single_channel(page))


@dataclass(frozen=True)
class Square:
    size: tuple[int, int]
    origin: tuple[int, int]
    scale: tuple[float, float]

    @classmethod
    def for_size(cls, w, h):
        if min(w, h) < 1:
            raise ValueError("Invalid page")
        factor = q.SIDE / max(w, h)
        x, y = max(1, round(w * factor)), max(1, round(h * factor))
        return cls((w, h), ((q.SIDE - x) // 2, (q.SIDE - y) // 2), (x / w, y / h))

    def plane(self, page):
        if self.size != page.size:
            raise ValueError("Page size mismatch")
        h, w = int(round(self.size[1] * self.scale[1])), int(round(self.size[0] * self.scale[0]))
        out = np.zeros((q.SIDE, q.SIDE), np.uint8)
        u, v = self.origin
        out[v : v + h, u : u + w] = single_channel(
            page.convert("L").resize((w, h), Image.Resampling.BILINEAR)
        )
        return out

    def to_square(self, boxes):
        return (np.asarray(boxes, np.float64) * np.tile(self.scale, 2) + np.tile(self.origin, 2)).astype(
            np.float32
        )

    def to_page(self, boxes):
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        if not np.isfinite(boxes).all():
            raise ValueError("Nonfinite proposals")
        pos = (boxes - np.tile(self.origin, 2)) / np.tile(self.scale, 2)
        return np.clip(np.rint(pos), 0, np.tile(self.size, 2)).astype(np.int32)


def valid(boxes):
    return (boxes[:, 2:] > boxes[:, :2]).all(axis=1)


def patches(plane, boxes):
    buf = np.zeros((len(boxes), q.HEIGHT, q.WIDTH), np.uint8)
    for i in np.flatnonzero(valid(boxes)):
        x, y, u, v = boxes[i]
        buf[i] = strip(plane[y:v, x:u])
    return buf
