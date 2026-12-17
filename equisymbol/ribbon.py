"""A line camera over a continuous raster with enforced internal boundaries.

Input pages go through the ordinary automatic band finder. No width, script,
box or line annotation comes from the caller. The optical head and all
language components remain those of the supplied frozen visual model.
"""

from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_left
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .page_flow import FlowReader, bands, grids, unpack, run_probabilities, GrayField
from .visual_cache import identity
from .visual_moments import BUCKETS
from .visual_features import MIN_POSTERIOR, SPAN
from .uncertain_page import Observation, PIXELS, MAX_CELLS
from .visual_moments import Bands
from .visual_features import Residual

BUDGETS = (1024, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 16384, 24576, 33024)
HEIGHT = 32


def dimensions(data):
    """The input stride is even, including two zero guard pixels per line."""
    if (
        not isinstance(data, np.ndarray)
        or data.ndim != 3
        or data.dtype != np.uint8
        or data.shape[1] != HEIGHT
        or not 1 <= len(data) <= 64
        or data.shape[2] < 2
        or data.shape[2] % 2
        or data.shape[2] * len(data) > 32768
    ):
        raise ValueError("Expected at most 64 gray bands, 32 high, within the camera budget")
    n, _, width = data.shape
    stride = width + 2
    need = stride * n
    return n, stride, need, BUDGETS[bisect_left(BUDGETS, need)]


def weave(array, bands, stride, length, budget):
    """Reuse one host buffer for pixels and the half-resolution boundary map."""
    array.fill(0)
    array[: HEIGHT * budget].reshape(HEIGHT, budget)[:, :length].reshape(HEIGHT, len(bands), stride)[
        :, :, :-2
    ] = bands.transpose(1, 0, 2)
    array[HEIGHT * budget : HEIGHT * budget + length // 2].reshape(len(bands), stride // 2)[:, :-1] = 1


def expose(net, buffer, capacity):
    """Clamp after every width-changing or width-mixing layer.

    With a horizontal radius of one, live responses have the same arguments
    as separate convolutions. The 1x1 output has no live dependencies across
    a gap. Bias at inactive locations is harmless after the last operation.
    """
    cut = HEIGHT * capacity
    mask = buffer[cut:].view(1, 1, 1, -1).to(net.dtype)
    x = buffer[:cut].view(1, 1, HEIGHT, capacity).to(net.dtype) / 255.0
    for block in net.body:
        if isinstance(block, Residual):
            residual = block.body[0](x) * mask
            residual = block.body[1](residual) * mask
            x = F.silu(residual + x)
        else:
            x = block(x) * mask
    location = net.locate(x).view(4, -1).T.float()
    return location, x.flatten(2)[0].T


@dataclass
class Shots:
    host: torch.Tensor
    plane: np.ndarray
    buffer: torch.Tensor
    graph: torch.cuda.CUDAGraph
    output: tuple


class Ribbon:
    """Single-owner recorder. Reuses scratch space only. No stored answer is consulted."""

    def __init__(self, detector: Bands, *, capture: bool):
        self.detector = detector
        self.device = detector.device
        self.dtype = detector.dtype
        self.bytes = detector.bytes
        self.captured = {}
        self.staging_bytes = 0
        self._validate()
        if capture:
            if self.device.type != "cuda":
                raise ValueError("CUDA capture requires a GPU")
            with torch.cuda.device(self.device), torch.inference_mode():
                current = torch.cuda.current_stream()
                lane = torch.cuda.Stream()
                lane.wait_stream(current)
                with torch.cuda.stream(lane):
                    for width in BUDGETS:
                        self.captured[width] = self._capture(width, lane)
                current.wait_stream(lane)

    def _validate(self):
        net = self.detector
        conv = [
            m for module in (net.body, net.locate) for m in module.modules() if isinstance(m, nn.Conv2d)
        ]
        expected = [(3, 2, 1)] + [(3, 1, 1)] * 11 + [(1, 1, 0)]
        if (
            len(net.body) != 8
            or [isinstance(m, Residual) for m in net.body] != [False] * 5 + [True] * 3
            or [(m.kernel_size[1], m.stride[1], m.padding[1]) for m in conv] != expected
            or any(m.training or m.dilation[1] != 1 or m.padding_mode != "zeros" for m in conv)
        ):
            raise ValueError("Unsupported camera radius, stride, or padding")

    def _capture(self, width, lane):
        size = HEIGHT * width + width // 2
        host = torch.zeros(size, dtype=torch.uint8, pin_memory=True)
        buffer = torch.zeros_like(host, device=self.device)
        self.staging_bytes += size
        for _ in range(3):
            expose(self.detector, buffer, width)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=lane):
            result = expose(self.detector, buffer, width)
        return Shots(host, host.numpy(), buffer, graph, result)

    @torch.inference_mode()
    def __call__(self, bands):
        n, stride, need, width = dimensions(bands)
        if self.captured:
            s = self.captured[width]
            weave(s.plane, bands, stride, need, width)
            s.buffer.copy_(s.host)
            s.graph.replay()
            a, b = s.output
        else:
            data = np.zeros(HEIGHT * width + width // 2, dtype="u1")
            weave(data, bands, stride, need, width)
            a, b = expose(self.detector, torch.from_numpy(data).to(self.device), width)

        def restore(x):
            y = x[: need // 2].reshape(n, stride // 2, -1)[:, :-1]
            # A returned tensor must survive another call using the same graph.
            return y.clone(memory_format=torch.contiguous_format) if self.captured else y

        return restore(a), restore(b)


MAX_QUESTION = 128


@dataclass
class Index:
    host: torch.Tensor
    columns: np.ndarray
    graph: torch.cuda.CUDAGraph
    out: torch.Tensor
    head: torch.Tensor
    mean: torch.Tensor


def address(columns, cuts, stride, question):
    """A signed one-based address. Negative denotes a visual gap."""
    count = len(cuts)
    if count > len(columns) - MAX_QUESTION or not 1 <= len(question) <= MAX_QUESTION:
        raise ValueError("Invalid page index")
    columns.fill(0)
    columns[:count] = (1 - 2 * cuts[:, 2]) * (cuts[:, 0] * (stride // 2) + cuts[:, 1] + 1)
    columns[-MAX_QUESTION : -MAX_QUESTION + len(question) if len(question) < MAX_QUESTION else None] = (
        question
    )


class Gather:
    """Gather located glyphs, project ink and integrate the optical alphabet together.

    Only for one bounded page pack and questions made from known shapes. The
    long question, unknown-glyph, extra-band and other paths stay available
    through the general observer. There is no document-specific capture.
    """

    def __init__(self, r):
        self.device = r.device
        self.captured = {}
        self.staging_bytes = 0
        with torch.cuda.device(self.device), torch.inference_mode():
            current = torch.cuda.current_stream()
            lane = torch.cuda.Stream()
            lane.wait_stream(current)
            with torch.cuda.stream(lane):
                self.bank = torch.zeros(
                    (max(BUDGETS) // 2, SPAN), device=self.device, dtype=r.bands.dtype
                )
                for n in BUCKETS:
                    self.captured[n] = self._build(r, n, lane)
            current.wait_stream(lane)

    def _build(self, r, n, lane):
        host = torch.zeros(n + MAX_QUESTION, dtype=torch.int32, pin_memory=True)
        self.staging_bytes += 4 * len(host)

        def run():
            record = host.to(self.device, non_blocking=True)
            addr = record[:n]
            query = record[n:].long()
            # Padding addresses are inert. No reduction crosses positions.
            states = self.bank.index_select(0, (addr.abs() - 1).clamp_min(0)).float()
            key = r.eye.key(states).to(r.keys.dtype)
            out, _, mean = r.contraction(
                key, r.keys, r.values, r.scale, r.space.slots, addr < 0, query, query >= 0, MIN_POSTERIOR
            )
            return out, r.embeddings.index_select(0, query), mean

        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=lane):
            out, head, mean = run()
        return Index(host, host.numpy(), graph, out, head, mean)

    def __call__(self, states, cuts, stride, labels):
        n = len(cuts)
        item = self.captured[next(k for k in BUCKETS if k >= n)]
        self.bank[: len(states)].copy_(states)
        address(item.columns, cuts, stride, labels)
        item.graph.replay()
        value = item.out[: 3 + len(labels)].cpu().numpy()[:, :n]
        if not np.isfinite(value).all():
            raise ArithmeticError("Invalid optical summary")
        # Outputs are valid across a second call or a new question on the same page.
        return value, item.head[: len(labels)].clone(), item.mean[:n].clone()


class RibbonReader(FlowReader):
    """A serial reader. Observe returns the original page and every cut."""

    @torch.inference_mode()
    def __init__(self, model, *, capture=False, sparse=True):
        super().__init__(model, capture=capture, sparse=sparse)
        self.bands = Ribbon(self.bands, capture=capture)
        self.gather = Gather(self) if capture else None

    @torch.inference_mode()
    def observe(self, question, source, *, controls=True):
        ordinary = super().observe
        if self.gather is None or controls or not self.sparse:
            return ordinary(question, source, controls=controls)
        prepared = self.model.prepare(question)
        q = prepared.working.visual
        if not 1 <= len(q) <= MAX_QUESTION:
            return ordinary(prepared, source, controls=False)
        im, plane, _ = unpack(source)
        if plane is None:
            return ordinary(prepared, source, controls=False)
        page, adjusted = bands(plane)
        _, grid, _ = next(grids(page, adjusted))
        if len(grid) != len(page.boxes):
            return ordinary(prepared, source, controls=False)

        n, stride, need, width = dimensions(grid)
        s = self.bands.captured[width]
        weave(s.plane, grid, stride, need, width)
        s.buffer.copy_(s.host, non_blocking=True)
        s.graph.replay()
        location, states = s.output
        labels = np.fromiter(
            (self.known.get(identity(g), -1) for g in q.cells), dtype=np.int32, count=len(q)
        )
        pos = location[: need // 2].cpu().numpy().reshape(n, stride // 2, 4)[:, :-1]
        cuts = page.cuts(0, pos)
        if len(cuts) == 0:
            raise ValueError("No detected centers")
        if len(cuts) + len(q) > MAX_CELLS or labels.min() < 0:
            return ordinary(prepared, source, controls=False)
        boxes = cuts[:, 3:].copy()
        if (boxes[:, 2:].astype("i8") - boxes[:, :2]).prod(1).sum() > 2 * PIXELS:
            raise ValueError("Excessive crop count or area")
        transfer, head, mean = self.gather(states[: need // 2], cuts, stride, labels)
        confidence = transfer[2].copy()
        confidence[cuts[:, 2].astype(bool)] = 1
        field = GrayField(im, boxes, transfer[1].astype("i4"), confidence, self.register, plane)
        soft = run_probabilities(labels, transfer[3:])
        return Observation(field, q, head, None, mean, None, soft, self.empty)
