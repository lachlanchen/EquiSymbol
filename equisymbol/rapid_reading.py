"""Single-page visual intervals with bounded search and a conditional second read.

`Direct` changes host work only. `Recheck` assumes a calibrated score range
from different pages. This does *not* bound the error of a new request.
Both implementations keep the ordinary path for photographs needing rectification.
An instance supports one caller at a time. For a trace use read_details().
"""

import copy
import ctypes as C
import math
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from radial import stream_exchange
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png
from .ink_span import answer, camera
from .ink_span.eye import TEMPERATURE
from .late_cuts import Plan, coordinates, draw
from .parallel_ink import Parallel, enqueue
from .visual_dialogue import print_run


@lru_cache(maxsize=1)
def kernels():
    """Compile in a private directory, then keep only the open handle."""
    with TemporaryDirectory(prefix="eqg-rapid-") as folder:
        lib = str(Path(folder, "search.so"))
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                lib,
            ],
            check=True,
            timeout=90,
        )
        module = C.CDLL(lib)
        p, i = C.c_void_p, C.c_int
        module.rapid_top2.argtypes = [p, i, i, p]
        module.rapid_fields.argtypes = [p, i, p, p]
        module.rapid_boxes.argtypes = [p, i, i, p, i, p]
        return module


def _pairs(scores, columns, minsize, maxsize):
    values = np.require(scores, dtype=np.float32, requirements=["C", "A"])
    if (
        values.ndim != 2
        or values.shape[1] != columns
        or not minsize <= len(values) <= maxsize
    ):
        raise ValueError("Unexpected window size")
    return values


def top2(scores, cap=128):
    """Best unpadded bounds, winning score, second score including ties."""
    if not isinstance(cap, int) or not 1 <= cap <= 128:
        raise ValueError("Invalid quote limit")
    x = _pairs(scores, 2, 1, 512)
    out = np.empty(4, dtype=np.float64)
    if kernels().rapid_top2(x.ctypes.data, len(x), cap, out.ctypes.data):
        raise ValueError("Invalid endpoint scores")
    return int(out[0]), int(out[1]), float(out[2]), float(out[3])


def two_windows(windows):
    """Offsets refer to original uncropped passage sites, also in the overlap."""
    best, second = None, -math.inf
    for offset, entries in windows:
        left, right, first, rival = top2(entries)
        row = (first, -(offset + left), -(offset + right))
        if best is None or row > best:
            if best is not None:
                second = max(second, best[0])
            best = row
        else:
            second = max(second, first)
        second = max(second, rival)
    if best is None:
        raise ValueError("Missing windows")
    return (-best[1], -best[2], best[0]), best[0] - second


def fields(scores):
    x = _pairs(scores, 5, 0, 8192)
    cuts = np.empty(6, np.int32)
    total = np.empty(1, np.float64)
    if kernels().rapid_fields(
        x.ctypes.data, len(x), cuts.ctypes.data, total.ctypes.data
    ):
        raise ValueError("Invalid fields")
    return tuple(cuts.tolist()), float(total[0])


def rectangles(raw, sites):
    pixels = np.require(raw, dtype=np.uint8, requirements=["A", "C"])
    x = np.require(sites, dtype=np.int64, requirements=["A", "C"])
    if (
        pixels.ndim != 3
        or pixels.shape[1] != 32
        or not 0 < len(pixels) <= 32
        or not 0 < pixels.shape[2] <= 16384
        or x.ndim != 2
        or x.shape[1] != 3
        or len(x) > 8192
    ):
        raise ValueError("Bad shape")
    out = np.empty((len(x), 4), np.int32)
    if kernels().rapid_boxes(
        pixels.ctypes.data,
        len(pixels),
        pixels.shape[2],
        x.ctypes.data,
        len(x),
        out.ctypes.data,
    ):
        raise ValueError("Unsupported detection")
    return out.tolist()


def render(image, passage, question, cuts, bounds):
    """Use the selected source pixels for both files, with no text round trip."""
    if bounds is None:
        return draw(image, passage, question, cuts, None)
    a, b, score = bounds
    if not (0 <= a < b <= len(passage) and b - a <= 128 and math.isfinite(score)):
        raise ValueError("Invalid quote")
    tape = Folio(tuple(Glyph.from_image(image.crop(box)) for box in passage[a:b]))
    payload = stream_exchange.dumps(lexicon().encode(tape))
    page, places = print_run.proof(tape)
    return answer.Answer(
        "complete", passage, question, cuts, (a, b), score, payload, png(page), places
    )


def copied(queue):
    return [(i, arr.cpu().numpy()) for i, arr in queue]


def discrepancy(first, full):
    """Endpoint perturbations over the entire request, including overlap."""
    lo = np.full(2, math.inf)
    hi = -lo
    if not first:
        raise ValueError("Missing windows")
    for (i, a), (j, b) in zip(first, full, strict=True):
        if i != j or a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or not len(a):
            raise ValueError("Unmatched endpoints")
        d = b.astype(np.float64) - a
        if not np.isfinite(d).all():
            raise ValueError("Ineligible low precision")
        lo = np.minimum(lo, d.min(0))
        hi = np.maximum(hi, d.max(0))
    return float(np.sum(hi - lo))


def threshold(ranges):
    if not ranges or not all(math.isfinite(x) and x >= 0 for x in ranges):
        raise ValueError("Supply calibration ranges")
    return max(1, math.ceil(8 * max(ranges))) / 8


class Direct(Parallel):
    """Same language inputs, unpadded full-precision language blocks."""

    def __init__(self, net):
        super().__init__(net)
        kernels()
        self.calibrate = False
        self.trace = None
        self.limit = None

    def read(self, image, question=None, *, auto=False, hard=False):
        return self.read_details(image, question, auto=auto, hard=hard)[0]

    @torch.inference_mode()
    def read_details(self, image, question=None, *, auto=False, hard=False):
        with self.lock, torch.cuda.device(self.device):
            self.trace = {"route": "ordinary"}
            if (
                question is not None
                or hard
                or (auto if isinstance(auto, bool) else any(auto))
            ):
                return self.net.read(image, question, auto=auto, hard=hard), self.trace
            raw = camera.line_array(camera.gray(image))
            if (
                len(raw) > 32
                or raw.shape[-1] > 16384
                or len(raw) * raw.shape[-1] > 384000
                or not raw.any((1, 2)).all()
            ):
                return self.net.read(image, auto=False), self.trace
            return self._picture(image, raw, False), self.trace

    def _picture(self, image, raw, hard):
        optical, reader = self.net.optical, self.net.language
        grid, vectors = optical.eye(torch.from_numpy(raw).to(self.device))
        ix = torch.where(grid[..., 0] >= 0)
        n = len(ix[0])
        if n > 8192:
            return self.net.read(image, auto=False)
        if n == 0:
            self.trace = {"route": "empty"}
            return draw(image, [], [], (0,) * 6, None)
        locations = self.location[:n]
        locations.copy_(coordinates(grid, ix), non_blocking=True)
        keys, vision = [], []
        for x in vectors[ix].split(512):
            queries = TEMPERATURE * F.normalize(x.float(), dim=-1)
            prob = (queries @ self.basis.T).float().softmax(-1)
            keys.append(prob @ self.basis)
            vision.append(prob @ reader.directions)
        labels = optical.regions(torch.cat(keys)[None])[0]
        cuts, _ = fields(labels.float().cpu().numpy())
        u, v, w, x = cuts[1:5]
        bounds = None
        self.trace = {"route": "no_interval"}
        valid = v > u and 0 < x - w <= 128
        if valid:
            marks = torch.cat(vision)
            p, q = marks[u:v], marks[w:x]
            pending = enqueue(reader, p, q, self.context)
        rect = rectangles(raw, locations.numpy())
        if valid:
            bounds = self._finish(reader, p, q, copied(pending))
        return render(image, rect[u:v], rect[w:x], cuts, bounds)

    def _finish(self, reader, p, q, scores):
        self.trace = {"route": "direct"}
        return two_windows(scores)[0]


class Recheck(Direct):
    """Reuse optical states within a call. Never reuse an earlier answer."""

    def __init__(self, net, limit, *, calibrate=False):
        super().__init__(net)
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("Bad margin")
        self.limit = float(limit)
        self.calibrate = calibrate
        with torch.inference_mode(), torch.cuda.device(self.device):
            self.first = (
                copy.deepcopy(net.language.reader).eval().requires_grad_(False).half()
            )
            self.context = Plan(self.first)

    def _finish(self, reader, p, q, scores):
        try:
            leader, gap = two_windows(scores)
        except ValueError:
            if self.calibrate:
                raise
            self.trace = {"route": "nonfinite"}
        else:
            sure = gap > self.limit
            self.trace = {
                "route": "first" if sure else "close",
                "gap": gap if math.isfinite(gap) else None,
            }
            if sure and not self.calibrate:
                return leader
        full = copied(enqueue(reader, p, q))
        winner = two_windows(full)[0]
        if self.calibrate:
            d = discrepancy(scores, full)
            changed = leader[:2] != winner[:2]
            if changed and gap > d:
                raise ArithmeticError("Score certificate failed")
            self.trace.update(
                bound=d,
                changed=changed,
                windows=len(full),
                sites=sum(len(x) for i, x in full),
            )
            return winner
        return winner
