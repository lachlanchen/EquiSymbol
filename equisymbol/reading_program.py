"""Shape programs for a frozen visual reader. No question or page cache.

The line detector and the projected visual keys retain their native dimensions.
One recorded calculation reduces the optical alphabet. A second emits a location
after the original host run calculation. Later calls overwrite the staging area.
Return-owned tensors remain valid for callers retaining earlier observations.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F

from radial.stream_visual_encoder import pick, GLYPH
from radial.stream_visual_quotation import frame
from . import page_flow as flow
from .visual_moments import BUCKETS, STEPS, STRIDE, INTERVAL
from .visual_runs import CHANNELS, MAX_CELLS
from .visual_features import MIN_POSTERIOR
from .visual_cache import identity
from .uncertain_page import Observation, Field

QUESTIONS = 96
WIDTHS = tuple(range(32, MAX_CELLS + 1, 32))


def ceiling(n, widths):
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= widths[-1]:
        raise ValueError("Out of range for this program")
    return next(w for w in widths if w >= n)


def matrices(net):
    """Only replace rounded copies that autocast creates per visit."""
    reader = net.encoder
    layers = [reader.skip, reader.separate, net.early, net.late]
    for block in (*reader.layers, *net.blocks):
        layers.extend([block.qkv, block.mix, block.gate, block.contract])
    if any(x.bias is not None or x.training or x.weight.requires_grad for x in layers):
        raise ValueError("Require the frozen bias-free visual layers")
    return {layer: layer.weight.to(torch.bfloat16) for layer in layers}


class Plan:
    """The four different parameter blocks have six physical visits."""

    def __init__(self, net, *, reference=False):
        self.net = net
        self.reference = reference
        self.weights = matrices(net)

    def linear(self, module, x):
        return F.linear(x, self.weights[module])

    def visit(self, layer, x, cs, mask):
        b, t, d = x.shape
        packed = self.linear(layer.qkv, layer.first(x)).reshape(b, t, 3, layer.heads, d // layer.heads)
        if self.reference:
            from radial.stream_visual_encoder import rotate

            q, k, v = packed.unbind(2)
            q, k = rotate(q, cs), rotate(k, cs)
        else:
            from .reading_program_tiles import turns

            q, k, v = turns(packed, cs)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, is_causal=False
        )
        x = x + self.linear(layer.mix, y.transpose(1, 2).reshape(b, t, d))
        g, u = self.linear(layer.gate, layer.second(x)).chunk(2, -1)
        return x + self.linear(layer.contract, F.silu(g) * u)

    def phases(self, n):
        m = (n + 3 + STRIDE - 1) // STRIDE
        return tuple(
            v[:, :, :width].to(torch.bfloat16).contiguous()
            for v, width in [(self.net.encoder.angle, m), (self.net.phase, n)]
        )

    def __call__(self, x, marks, sizes, phase):
        net = self.net
        encoder = net.encoder
        b, t, d = x.shape
        if b != 1 or d != 128 or marks.shape != (1, t, CHANNELS):
            raise ValueError("Use a single aligned visual question and page")
        src, role, live, dst, valid = frame(sizes, t, STRIDE)
        active = role[..., None] == GLYPH
        opt = torch.where(active, pick(x, src), encoder.special(role).to(x.dtype))
        features = pick(marks, src).masked_fill(~active, 0)
        z = opt + self.linear(net.early, features).to(opt.dtype)
        h = z.view(1, z.size(1) // STRIDE, -1)
        attend = live.reshape(1, -1, STRIDE).any(-1)[:, None, None, :]
        for j in STEPS:
            h = self.visit(encoder.layers[j], h, phase[0], attend)
        split = self.linear(encoder.separate, encoder.finish(h)).view(1, z.size(1), -1)
        y = pick(encoder.out(split + self.linear(encoder.skip, z)), dst) + self.linear(net.late, marks)
        for block in net.blocks:
            y = self.visit(block, y, phase[1], valid[:, None, None, :])
        value = net.answer(y.masked_fill(~valid[..., None], 0), sizes)
        prob, idx = value.float().softmax(-1).max(-1)
        return torch.stack([idx.float(), prob], -1)


def capture(lane, execute):
    for _ in range(3):
        execute()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=lane):
        state = execute()
    return graph, state


class Language:
    """One model state per reader. Only transfers for this request are recorded."""

    def __init__(self, plan, device, lane, n):
        self.device = device
        self.phases = plan.phases(n)
        self.x = torch.zeros((1, n, 128), dtype=torch.bfloat16, device=device)
        self.h = torch.zeros((n + 1, CHANNELS), dtype=torch.float32, pin_memory=True)
        self.host = self.h.numpy()
        self.host[0, :2] = (1, n - 1)
        layout = torch.zeros_like(self.h, device=device)
        self.answer = torch.empty((1, 2), dtype=torch.float32, pin_memory=True)
        self.reply = self.answer.numpy()

        def evaluate():
            layout.copy_(self.h, non_blocking=True)
            limits = layout[:1, :2].long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = plan(self.x, layout[1:][None], limits, self.phases)
            self.answer.copy_(out, non_blocking=True)
            return layout, out

        self.graph, self.banks = capture(lane, evaluate)

    def run(self, x, marks, m):
        n = len(x)
        self.host[0, :2] = (m, n - m)
        self.host[1 : 1 + n] = marks
        self.host[1 + n :].fill(0)
        self.x[0, :n].copy_(x)
        self.x[0, n:].zero_()
        self.graph.replay()
        torch.cuda.current_stream(self.device).synchronize()
        code, p = self.reply[0].tolist()
        a, width = divmod(int(code), INTERVAL)
        if not m <= a < a + width + 1 <= n or not 0 <= p <= 1:
            raise ArithmeticError("Program returned an invalid decision")
        return a - m, a + width + 1 - m, p


class Attention:
    def __init__(self, net, device, lane):
        self.device = device
        self.plan = Plan(net)
        self.captured = {n: Language(self.plan, device, lane, n) for n in BUCKETS}

    @torch.inference_mode()
    def __call__(self, x, marks, m):
        n = len(x)
        if (
            x.shape != (n, 128)
            or x.device != self.device
            or not 0 < m < n <= MAX_CELLS
            or marks.shape != (n, CHANNELS)
            or marks.dtype != np.float32
        ):
            raise ValueError("Require measured positions, marks and split")
        return self.captured[ceiling(n, BUCKETS)].run(x, marks, m)


@dataclass(frozen=True)
class Signals:
    word: torch.Tensor
    page: torch.Tensor
    probs: np.ndarray


class Camera:
    def __init__(self, reader, lane, width):
        device = reader.device
        self.device = device
        self.x = torch.zeros((width, 256), dtype=torch.float16, device=device)
        self.h = torch.zeros(QUESTIONS + width, dtype=torch.int32, pin_memory=True)
        self.index = self.h.numpy()
        temp = torch.empty_like(self.h, device=device)
        self.output = torch.empty((QUESTIONS + 3, width), dtype=torch.float32, pin_memory=True)
        self.dense = self.output.numpy()

        def measure():
            temp.copy_(self.h, non_blocking=True)
            ids = temp[:QUESTIONS]
            query = ids.long()
            hand = reader.embeddings.index_select(0, query)
            out, _, mean = reader.contraction(
                self.x,
                reader.keys,
                reader.values,
                reader.scale,
                reader.space.slots,
                temp[QUESTIONS:].bool(),
                query,
                ids >= 0,
                MIN_POSTERIOR,
            )
            self.output.copy_(out, non_blocking=True)
            return temp, hand, mean, out

        self.graph, self.buffers = capture(lane, measure)

    def run(self, x, labels, space):
        n = len(x)
        m = len(labels)
        self.index[:m] = labels
        self.index[m:QUESTIONS].fill(0)
        self.index[QUESTIONS : QUESTIONS + n] = space
        self.index[QUESTIONS + n :].fill(0)
        self.x[:n].copy_(x)
        self.x[n:].zero_()
        self.graph.replay()
        _, hand, mean, _ = self.buffers
        q = hand[:m].clone()
        y = mean[:n].clone()
        torch.cuda.current_stream(self.device).synchronize()
        p = self.dense[: 3 + m, :n].copy()
        if not np.isfinite(p).all():
            raise ArithmeticError("Invalid camera estimate")
        return Signals(q, y, p)


def pack_field(im, plane, boxes, gaps, signals, register, q, labels, empty):
    vals = signals.probs
    selected = vals[1].astype("i4")
    confidence = vals[2].copy()
    confidence[gaps] = 1
    args = (im, boxes, selected, confidence, register)
    field = Field(*args) if plane is None else flow.GrayField(*args, plane)
    soft = flow.run_probabilities(labels, vals[3:])
    return Observation(field, q, signals.word, None, signals.page, None, soft, empty)


class Program(flow.FlowReader):
    """Read one request at a time. Others use the ordinary source-preserving path."""

    @torch.inference_mode()
    def __init__(self, model):
        super().__init__(model, capture=False)
        device = self.device
        if device.type != "cuda":
            raise ValueError("Use FlowReader directly for a CPU deployment")
        self.counts = Counter()
        with torch.cuda.device(device):
            start = torch.cuda.current_stream()
            lane = torch.cuda.Stream()
            lane.wait_stream(start)
            with torch.cuda.stream(lane):
                self.optics = {n: Camera(self, lane, n) for n in WIDTHS}
                self.attention = Attention(self.net, device, lane)
            start.wait_stream(lane)
            lane.synchronize()
        self.host_bytes = sum(x.h.nbytes + x.output.nbytes for x in self.optics.values()) + sum(
            x.h.nbytes + x.answer.nbytes for x in self.attention.captured.values()
        )
        self.packed_bytes = sum(x.nbytes for x in self.attention.plan.weights.values())

    @torch.inference_mode()
    def observe(self, question, source, *, controls=True):
        q = self.model.prepare(question).working.visual
        if controls or not 1 <= len(q) <= QUESTIONS:
            self.counts["control" if controls else "length"] += 1
            return super().observe(question, source, controls=controls)
        labels = np.asarray([self.known.get(identity(g), -1) for g in q.cells], dtype=np.int32)
        if labels.min() < 0:
            self.counts["unlisted"] += 1
            return super().observe(question, source, controls=False)

        im, plane, _ = flow.unpack(source)
        boxes, gap, states = self._located(plane) if plane is not None else self._centers(im)
        if len(q) + len(boxes) > MAX_CELLS:
            self.counts["wide"] += 1
            return super().observe(question, source, controls=False)

        # Project with the native, measured row count. Padding begins only
        # where the row-by-row alphabet contraction is independent of it.
        x = self.eye.key(states)  # copy_ into the program's half buffer performs the same cast
        self.counts["program"] += 1
        signal = self.optics[ceiling(len(boxes), WIDTHS)].run(x, labels, gap)
        return pack_field(im, plane, boxes, gap, signal, self.register, q, labels, self.empty)
