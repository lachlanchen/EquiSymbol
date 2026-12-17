"""Process a group of lines without allowing context to cross a line break.

Two quiet input columns become one interior boundary column. That column
is erased at every layer which mixes horizontal neighbors. The trained camera
has horizontal stride two at its entrance and span three thereafter.
"""

from __future__ import annotations

from collections import Counter
from copy import copy
import numpy as np
import torch
from torch import nn

from . import page_flow as flow
from .focused import Focus, Launcher, stage, PROMPT
from .phrase_system import LIMIT, Observed
from .reading_program import capture
from .visual_cache import identity
from .visual_features import SPAN, MIN_POSTERIOR, Residual

SIZES = (2048, 3072, 4096, 5120, 6144, 7168, 8192, 9216, 10240, 12288, 16384, 24576, 33024)
LINES = 64


def length(grid):
    if grid.ndim != 3 or grid.shape[1] != 32 or grid.dtype != np.uint8:
        raise ValueError("Expected upright strips of height 32")
    n, _, w = grid.shape
    if not (0 < n <= LINES and 0 < w and w % 2 == 0 and w * n <= 32768):
        raise ValueError("Invalid camera strip")
    width = n * (w + 2)
    return width, next(k for k in SIZES if k >= width)


def pack(grid, host, edges):
    """Replace every active column, both guards and the complete unused tail."""
    used, _ = length(grid)
    n, _, w = grid.shape
    if (
        host.ndim != 2
        or host.shape[0] != 32
        or host.shape[1] < used
        or host.shape[1] % 2
        or host.dtype != np.uint8
        or not host.flags.c_contiguous
        or edges.shape != (LINES,)
        or edges.dtype != np.int64
    ):
        raise ValueError("Insufficient storage for the packed lines")
    rows = host[:, :used].reshape(32, n, w + 2)
    rows[:, :, :w] = grid.transpose(1, 0, 2)
    rows[:, :, w:] = 0
    host[:, used:] = 0
    stride = w // 2 + 1
    edges[:n] = np.arange(1, n + 1) * stride - 1
    edges[n:] = used // 2 - 1
    return stride


def check_filters(body, locate):
    """Reject new stencils unless their dependence on the border has been checked."""
    for index, layer in enumerate(body):
        if index < 5:
            if len(layer) != 2 or not isinstance(layer[1], nn.SiLU):
                raise ValueError("Unexpected camera nonlinearity")
        elif not isinstance(layer, Residual):
            raise ValueError("Unknown camera block")
    layers = [x for group in (body, locate) for x in group.modules() if isinstance(x, nn.Conv2d)]
    plan = [
        (x.kernel_size[-1], x.stride[-1], x.padding[-1], x.dilation[-1], x.padding_mode) for x in layers
    ]
    if len(body) != 8 or plan != [(3, 2, 1, 1, "zeros")] + [(3, 1, 1, 1, "zeros")] * 11 + [
        (1, 1, 0, 1, "zeros")
    ]:
        raise ValueError("Each hidden convolution must read at most one neighbor on either side")


def propagate(bands, source, edges):
    """The encoder is frozen. All operations here are inference only."""
    x = source.reshape(1, 1, 32, -1).to(bands.dtype) / 255.0
    for index, layer in enumerate(bands.body):
        if index < 5:
            x = layer(x)
        else:
            first, second = layer.body
            u = first(x)
            u.index_fill_(-1, edges, 0.0)
            x = torch.nn.functional.silu(second(u) + x)
        x.index_fill_(-1, edges, 0.0)
    # A 3-wide output filter followed by a pointwise filter has no
    # subsequent horizontal convolution. All guard logits are discarded.
    z = bands.locate(x)
    return z[0, :, 0, :].T.float(), x[0, :, 0, :].T


class Strips:
    """One compiled optical entrance for a range of band lengths."""

    def __init__(self, bands, lane, width, shared):
        self.device = bands.device
        self.input = torch.zeros((32, width), dtype=torch.uint8, pin_memory=True)
        self.seams = torch.zeros(LINES, dtype=torch.long, pin_memory=True)
        self.result = torch.empty((width // 2, 4), dtype=torch.float32, pin_memory=True)
        self.view = self.result.numpy()
        self.write = self.input.numpy()
        self.edges = self.seams.numpy()
        self.bytes = self.input.nbytes + self.seams.nbytes + self.result.nbytes
        incoming = torch.zeros_like(self.input, device=self.device)
        edges = torch.zeros_like(self.seams, device=self.device)

        def evaluate():
            incoming.copy_(self.input, non_blocking=True)
            edges.copy_(self.seams, non_blocking=True)
            loc, x = propagate(bands, incoming, edges)
            shared[: x.shape[0]].copy_(x)
            self.result.copy_(loc, non_blocking=True)
            return incoming, edges, loc

        self.graph, self.buffers = capture(lane, evaluate)

    def extract(self, grid, page):
        stride = pack(grid, self.write, self.edges)
        self.graph.replay()
        torch.cuda.current_stream(self.device).synchronize()
        locations = self.view[: len(grid) * stride].reshape(len(grid), stride, 4)
        # The last, guard column is outside the valid region of every
        # group in Print.cuts, even for a row with the maximal width.
        cuts = page.cuts(0, locations)
        if not len(cuts):
            raise ValueError("No detected centers")
        boxes = cuts[:, 3:].copy()
        if (
            np.prod(boxes[:, 2:].astype("i8") - boxes[:, :2], axis=1).sum() > 2 * flow.PIXELS
            or len(cuts) > flow.MAX_OUTPUT
        ):
            raise ValueError("Excessive crop count or area")
        index = cuts[:, 0] * stride + cuts[:, 1]
        return boxes, cuts[:, 2].astype(bool), index


class Recognize:
    """Gather detected centers and compute the question-dependent evidence together."""

    def __init__(self, reader, lane, width, features):
        from .focused_tiles import selected

        device = self.device = reader.device
        self.width = width
        self.meta = torch.zeros(PROMPT + 2 * width, dtype=torch.int32, pin_memory=True)
        self.result = torch.empty((3 + PROMPT, width), dtype=torch.float32, pin_memory=True)
        self.args = self.meta.numpy()
        self.out = self.result.numpy()
        self.bytes = self.meta.nbytes + self.result.nbytes
        device_args = torch.zeros_like(self.meta, device=device)

        def evaluate():
            device_args.copy_(self.meta, non_blocking=True)
            query, points, gap = device_args.split((PROMPT, width, width))
            # Unknown raw glyphs use the unmodified reader's open pathway.
            ids = query.long()
            states = features.index_select(0, points.long())
            x = reader.eye.key(states.float()).to(reader.keys.dtype)
            out, winner = selected(
                x,
                reader.keys,
                reader.scale,
                reader.space.slots,
                gap.bool(),
                ids,
                query >= 0,
                MIN_POSTERIOR,
            )
            head = reader.embeddings.index_select(0, ids)
            field = reader.embeddings.index_select(0, winner)
            self.result.copy_(out, non_blocking=True)
            return head, field, device_args, out, features

        self.graph, self.buffers = capture(lane, evaluate)

    def run(self, labels, indices, gap):
        q, n = len(labels), len(indices)
        if not 0 < q <= PROMPT or stage(n) != self.width or len(gap) != n:
            raise ValueError("Invalid recognition layout")
        x = self.args
        x.fill(0)
        x[:q] = labels
        x[PROMPT : PROMPT + n] = indices
        x[PROMPT + self.width : PROMPT + self.width + n] = gap
        self.graph.replay()
        head, field = self.buffers[:2]
        # A returned observation must survive the next use of the buffers.
        h, p = head[:q].clone(), field[:n].clone()
        torch.cuda.current_stream(self.device).synchronize()
        y = self.out[: 3 + q, :n].copy()
        if not np.isfinite(y).all():
            raise ArithmeticError("Invalid optical result")
        return y, h, p


def prepared(execution):
    """Move only the existing autocasts of frozen linear weights out of replay."""
    result = copy(execution)

    def convert(module):
        if isinstance(module, nn.Linear):
            saved = copy(module)
            saved._parameters = {
                k: None if v is None else nn.Parameter(v.to(torch.bfloat16), requires_grad=False)
                for k, v in module._parameters.items()
            }
            return saved
        if not module._modules:
            return module
        out = copy(module)
        out._modules = {k: convert(m) for k, m in module._modules.items()}
        return out

    result.net = convert(execution.net)
    return result


class Packed(Focus):
    """A serial, single-device execution of the original trained model."""

    @torch.inference_mode()
    def __init__(self, reader):
        self.base = reader
        self.language, self.model = reader.language, reader.model
        self.device = reader.device
        if self.device.type != "cuda":
            raise ValueError("Require a CUDA reader")
        self.register = reader.register
        self.routes = Counter()
        self.slots = reader.rank[reader.space.slots.cpu().numpy()]
        check_filters(reader.bands.body, reader.bands.locate)
        with torch.cuda.device(reader.device):
            parent = torch.cuda.current_stream()
            lane = torch.cuda.Stream()
            lane.wait_stream(parent)
            with torch.cuda.stream(lane):
                self.overlap = torch.zeros(
                    (SIZES[-1] // 2, SPAN), device=self.device, dtype=reader.bands.dtype
                )
                self.canvas = {s: Strips(reader.bands, lane, s, self.overlap) for s in SIZES}
                self.optics = {
                    i: Recognize(reader, lane, i, self.overlap) for i in range(64, LIMIT + 1, 64)
                }
                self.compute = prepared(reader.attention)
                self.attention = Launcher(self.compute, lane)
            parent.wait_stream(lane)
            lane.synchronize()
        self.host_bytes = sum(t.bytes for t in (*self.canvas.values(), *self.optics.values())) + sum(
            w.pinned.nbytes + w.score.nbytes for w in self.attention.windows.values()
        )

    @classmethod
    def load(cls, manifest, checksum, device="cuda:0", *, short=False):
        if short:
            from .geometry_system import System
        else:
            from .phrase_system import System
        return cls(System.load(manifest, checksum, device=device, capture=False))

    @torch.inference_mode()
    def observe(self, question, source, *, controls=False):
        r = self.base

        def original(kind):
            self.routes[kind] += 1
            return r.observe(question, source, controls=controls)

        q = r.model.prepare(question).working.visual
        if not 1 <= len(q) <= PROMPT:
            return original("question_length")
        labels = np.fromiter((r.known.get(identity(g), -1) for g in q.cells), dtype="i4", count=len(q))
        if labels.min() < 0:
            return original("unknown_question_glyph")
        im, plane, _ = flow.unpack(source)
        if plane is None:
            return original("color")
        page, adjusted = flow.bands(plane)
        grid = next(flow.grids(page, adjusted))[1]
        if len(grid) != len(page.boxes) or grid.shape[2] >= 32768:
            return original("multiple_groups")
        _, limit = length(grid)
        boxes, gaps, ids = self.canvas[limit].extract(grid, page)
        if len(q) + len(boxes) > LIMIT:
            return original("width")
        y, head, rows = self.optics[stage(len(boxes))].run(labels, ids, gaps)
        choice = y[1].astype("i4")
        confidence = y[2].copy()
        confidence[gaps] = 1
        field = flow.GrayField(im, boxes, choice, confidence, r.register, plane)
        structure = flow.run_probabilities(labels, y[3:])
        keys = np.concatenate((self.slots[labels], r.rank[choice]))
        self.routes["packed"] += 1
        return Observed(field, q, head, rows, structure, keys)
