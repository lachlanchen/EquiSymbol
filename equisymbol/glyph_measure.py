"""Convert a line of density predictions into ordered, photographed glyphs.

The neural output has one measure over the image width. Intersections in
cumulative mass coordinates form an ordered sparse coupling. There is no
dictionary, transcription, reference length or question in this step.
"""

from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from . import camera_intervals, leaf
from .ink_span import camera
from .printed_answer import Reading


@dataclass(frozen=True)
class Transport:
    count: int
    slot: np.ndarray
    site: np.ndarray
    weight: np.ndarray

    def mean(self, value):
        x = np.asarray(value)
        return np.bincount(
            self.slot, weights=self.weight * x[self.site], minlength=self.count
        )


def transport(mass):
    """Integrate between consecutive predicted counts in O(sites+count) space."""
    a = np.asarray(mass, dtype=np.float64)
    if (
        a.ndim != 1
        or len(a) > 4096
        or not np.isfinite(a).all()
        or (a < 0).any()
        or (a > 1).any()
    ):
        raise ValueError("Use up to 4096 finite site masses in [0,1]")
    levels = a.cumsum(dtype=np.float64)
    total = levels[-1] if len(levels) else 0.0
    n = int(np.floor(total + 0.5))
    if not n:
        empty = np.empty(0, np.int64)
        return Transport(0, empty, empty, empty.astype(float))
    levels *= n / total
    np.minimum(levels, n, out=levels)
    levels[-1] = n
    # Cut at each source boundary and each integer. Each open interval
    # belongs to exactly one output slot and one positive-mass source.
    change = np.union1d(levels, np.arange(n + 1))
    slot = change[:-1].astype(np.int64)
    site = np.searchsorted(levels, change[:-1], side="right")
    weight = np.diff(change)
    if (
        len(weight) > len(a) + n - 1
        or len(slot) == 0
        or slot[-1] != n - 1
        or site[-1] >= len(a)
    ):
        raise ArithmeticError("Invalid reading measure")
    return Transport(n, slot, site, weight)


def centers(plan, width):
    """A legal integer projection. Keep all positions even on numerical ties."""
    pos = plan.mean(np.arange(len(width)) * 4 + 1.5)
    index = np.arange(plan.count)
    mid = np.floor(pos + 0.5).astype(np.int64)
    order = index + np.clip(
        np.maximum.accumulate(mid - index), 0, 4 * len(width) - plan.count
    )
    sizes = np.maximum(1, np.rint(plan.mean(width)).astype(np.int64))
    return order, sizes


def mean_queries(z, slots):
    if not slots:
        return z.new_empty((0, z.shape[-1]))
    site, slot, weight = (np.concatenate(part) for part in zip(*slots, strict=True))
    raw = F.normalize(z.reshape(-1, z.shape[-1]).float(), dim=1)
    sites, factor = (torch.as_tensor(y, device=z.device) for y in (site, weight))
    # The intervals have disjoint interiors. Use sorted contiguous sums so
    # different words never race while accumulating their directions.
    lengths = np.bincount(slot)
    if not (lengths > 0).all() or (np.diff(slot) < 0).any():
        raise ArithmeticError("Nonconsecutive glyph positions")
    values = raw.index_select(0, sites) * factor.float()[:, None]
    return torch.segment_reduce(
        values, "sum", lengths=torch.as_tensor(lengths, device=z.device), axis=0
    )


@torch.inference_mode()
def continuous(eye, picture):
    """Run the trained stride-four eye. Extract at most one tape per line."""
    rows = camera.auto_lines(camera.gray(picture))
    if not rows:
        return [], None
    width = max(r[0].shape[1] for r in rows)
    if width * len(rows) > 384000:
        raise ValueError("Split the page into shorter passages")
    image = np.zeros((len(rows), 32, width), dtype=np.uint8)
    for j, (r, *_) in enumerate(rows):
        image[j, :, : r.shape[1]] = r
    boxes = []
    projected = []
    for i in range(0, len(rows), 32):
        grid, z = eye(torch.from_numpy(image[i : i + 32]).to(eye.basis.device))
        mass = grid[..., 0].float().sigmoid()
        size = grid[..., 5:].float().softmax(-1) @ torch.arange(
            1, 33, dtype=torch.float32, device=z.device
        )
        attrs = torch.stack((mass, size), dim=1).cpu().numpy()
        assignments = []
        filled = 0
        for j, (values, lengths) in enumerate(attrs):
            line, y, b, scale = rows[i + j]
            sites = line.shape[-1] // 4
            plan = transport(values[:sites])
            if not plan.count:
                continue
            mid, spans = centers(plan, lengths[:sites])
            crops = camera.split_line(line, mid, spans)
            if not crops:
                continue
            if len(crops) != plan.count:
                raise ArithmeticError("Lost visual positions")
            for start, stop in crops:
                x = min(picture.width - 1, round(start * scale))
                right = min(picture.width, max(x + 1, round(stop * scale)))
                boxes.append((x, y, right, b))
            assignments.append(
                (plan.site + j * grid.size(1), plan.slot + filled, plan.weight)
            )
            filled += plan.count
        if len(boxes) > 8192:
            raise ValueError("More than 8192 detected marks")
        if filled:
            projected.append(mean_queries(z, assignments))
    return boxes, torch.cat(projected) if projected else None


@torch.inference_mode()
def scan(net, eye, picture, method):
    """Apply only to adaptive pictures. Use the original questions and grids unchanged."""
    if method == "point":
        return camera_intervals.scan(
            SimpleNamespace(optical=SimpleNamespace(eye=eye), language=net.language),
            picture,
            True,
        )
    if method != "density":
        raise ValueError("Select independent points or integrated density")
    boxes, u = continuous(eye, picture)
    bank = net.language.directions
    if u is None:
        return camera.Sequence([], bank[:0], eye.basis[:0], [])
    if len(u) != len(boxes):
        raise ArithmeticError("Incorrect tape length")
    keys = eye.keys()
    vectors = []
    layout = []
    mass = []
    for x in u.split(512):
        p = eye.read(x)
        vectors.append(p @ bank)
        layout.append(p @ keys)
        mass.append(p.amax(dim=1))
    return camera_intervals.recut(
        picture,
        camera.Sequence(
            boxes, torch.cat(vectors), torch.cat(layout), torch.cat(mass).cpu().tolist()
        ),
    )


@dataclass(frozen=True)
class Optics:
    eye: torch.nn.Module
    method: str
    stamp: str

    def see(self, net, view):
        if not view.adaptive:
            return camera_intervals.scan(net, view.picture, False)
        return scan(net, self.eye, view.picture, self.method)

    @torch.inference_mode()
    def read(self, desk, encoded, question):
        """One photo and any standard Leaf query, with source-addressed ink."""
        tic = perf_counter()
        page = leaf.surface(leaf.photo(encoded), True)
        prompt = leaf.surface(question, True)
        net = desk.adaptive
        if (
            net is None
            or net.optical is not desk.reader.model.optical
            or net.language is not desk.reader.model.language
        ):
            raise ValueError("Use a shared photographic reader")
        device = net.language.directions.device
        if device != self.eye.basis.device:
            raise ValueError("Mismatched reader device")
        ready = perf_counter()
        p = self.see(net, page)
        q = self.see(net, prompt)
        decided = None

        def clock():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return perf_counter()

        def decide(x, y):
            nonlocal decided
            result = net.language.passage(x, y)
            decided = clock()
            return result

        reply = camera_intervals.draw(
            SimpleNamespace(language=SimpleNamespace(passage=decide)),
            page.picture,
            p,
            q,
            None,
        )
        if decided is None:
            decided = clock()
        chosen = reply.passage[slice(*reply.span)] if reply.span else []
        if reply.status == "complete":
            if not chosen:
                raise ArithmeticError("Empty answer")
            leaf.check_answer(page.picture, chosen, reply.png, reply.eqg, reply.places)
        end = perf_counter()
        return Reading(
            reply,
            chosen,
            (page.adaptive, prompt.adaptive),
            ready - tic,
            decided - ready,
            end - decided,
        )
