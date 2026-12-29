"""A strip camera for the visual window reader, with an optional paper-only gap.

An inserted mark names a rectangle on the page. The evidence view exposes
that rectangle at its original size and colour. The learned reader receives
the same blank class that a predicted interword space would have supplied.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
from safetensors.torch import load
import torch

from . import window_reader as limits
from .geometry_system import System
from .visual_features import Camera
from .visual_moments import Bands
from .window_system import Reader


def paper_gaps(plane, boxes, spaces):
    """Return pairs of insertion indices and source rectangles in reading order."""
    n = len(boxes)
    if (
        plane.ndim != 2
        or plane.dtype != np.uint8
        or boxes.shape != (n, 4)
        or spaces.shape != (n,)
        or boxes.dtype.kind not in "iu"
        or spaces.dtype.kind != "b"
    ):
        raise ValueError("Use an intensity image and aligned source boxes")
    if n >= limits.PAGE or spaces.sum() * 20 < n:
        return ()
    breaks = np.flatnonzero(
        (boxes[1:, 1] >= boxes[:-1, 3]) & (~spaces[:-1]) & (~spaces[1:])
    )
    if not len(breaks):
        return ()
    height, width = plane.shape
    result = []
    for prev in breaks:
        x, top, right, bottom = map(int, boxes[prev])
        if not 0 <= x < right <= width or not 0 <= top < bottom <= height:
            raise ValueError("Mark lies outside photograph")
        w = max(1, (bottom - top + 1) // 3)
        if width - right < w:
            continue
        # Move outwards by one strip to avoid ringing around the last letter.
        # A clipped page with no light strip retains the original adjacency.
        for start in (right, min(width - w, right + w)):
            tile = plane[top:bottom, start : start + w]
            if tile.min() >= 224 and int(tile.sum()) >= 245 * tile.size:
                result.append((int(prev) + 1, (start, top, start + w, bottom)))
                break
        if len(result) + n >= limits.PAGE:
            break
    return tuple(result)


def insert(plane, result):
    boxes, spaces, states = result
    if len(boxes) != len(states):
        raise ValueError("Camera length mismatch")
    gaps = paper_gaps(plane, boxes, spaces)
    if not gaps:
        return result, ()
    keep = np.ones(len(boxes) + len(gaps), bool)
    idx = np.asarray([at + k for k, (at, _) in enumerate(gaps)], np.int64)
    keep[idx] = False
    seq = np.empty((len(keep), 4), np.int32)
    seq[keep] = boxes
    seq[idx] = np.asarray([box for _, box in gaps], np.int32)
    flags = ~keep
    flags[keep] = spaces
    # A gap is forced by the separate mask in the shape kernel. Keep a
    # finite value in the placeholder row. No query enters this computation.
    address = keep.cumsum(dtype=np.int64) - 1
    states = states.index_select(0, torch.as_tensor(address, device=states.device))
    return (seq, flags, states), tuple(idx.tolist())


class Continuous(System):
    restore_spaces: bool
    extra: tuple

    def _located(self, plane):
        raw = super()._located(plane)
        if not self.restore_spaces:
            self.extra = ()
            return raw
        result, self.extra = insert(plane, raw)
        return result

    def _centers(self, im):
        raw = super()._centers(im)
        if not self.restore_spaces:
            self.extra = ()
            return raw
        result, self.extra = insert(np.asarray(im.convert("L")), raw)
        return result


@torch.inference_mode()
def adapt(base, *, camera=None, sha256=None, spaces=True):
    """Create a serial view of an installed reader, sharing its answer weights."""
    if (
        not isinstance(base, Reader)
        or type(base.system) is not System
        or base.arm != "joint"
    ):
        raise ValueError("Start from the joint reader")
    if not isinstance(spaces, bool) or (camera is None) != (sha256 is None):
        raise ValueError("An optional camera requires its checksum")
    system = object.__new__(Continuous)
    system.__dict__.update(vars(base.system))
    system.restore_spaces = spaces
    system.extra = ()
    if camera is not None:
        import hashlib

        src = Path(camera).read_bytes()
        if hashlib.sha256(src).hexdigest() != sha256:
            raise ValueError("Wrong camera")
        eye = Camera()
        eye.load_state_dict(load(src), strict=True)
        if any(not torch.isfinite(x).all() for x in eye.state_dict().values()):
            raise ValueError("Invalid eye")
        system.eye = eye.eval().requires_grad_(False).to(system.device)
        system.bands = Bands(system.eye, system.device)
        system.scale = system.eye.scale()
    return Reader(system, base.arm, base.cuts, base.pin)
