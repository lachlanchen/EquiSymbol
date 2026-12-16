"""Sufficient inputs for the frozen attention stack, starting at a visual distribution.

If the multimodal observation is a point, this is the original reader. For
each position the model receives the conditional mean of the learned optical
representation and, optionally, of every repeated-pattern indicator.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from radial.stream_visual_encoder import pick, GLYPH
from radial.stream_visual_quotation import frame
from radial.stream_image_pointer import INTERVAL
from .context_reader import STEPS, STRIDE
from .visual_features import Residual
from .visual_runs import CHANNELS, MAX_CELLS

MODES = ("point", "mean", "runs")
BUCKETS = (192, 384, 576, 768, 960)


def fold(layer):
    """Collapse each frozen affine normalization into the preceding convolution."""
    if layer.training:
        raise ValueError("Camera must be frozen")
    if isinstance(layer, nn.Sequential):
        parts = []
        for sub in layer:
            if isinstance(sub, nn.BatchNorm2d):
                if not parts or not isinstance(parts[-1], nn.Conv2d):
                    raise ValueError("Expected a paired convolution and normalization")
                parts[-1] = fuse_conv_bn_eval(parts[-1], sub)
            else:
                parts.append(fold(sub))
        return nn.Sequential(*parts).eval().requires_grad_(False)
    if isinstance(layer, Residual):
        block = object.__new__(Residual)
        nn.Module.__init__(block)
        block.body = fold(layer.body)
        return block.eval().requires_grad_(False)
    if isinstance(layer, nn.Conv2d):
        # This last convolution has no normalization. Do not mutate a shared
        # parameter when switching the frozen copy to a reduced precision.
        from copy import deepcopy

        return deepcopy(layer)
    if isinstance(layer, nn.SiLU):
        return nn.SiLU().eval()
    raise TypeError(type(layer))


class Bands:
    """Frozen convolutional factors. Shared projections remain in the source model."""

    def __init__(self, net, device):
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.body, self.locate = tuple(
            fold(part).to(dtype=self.dtype, memory_format=torch.channels_last)
            for part in (net.body, net.locate)
        )
        self.bytes = sum(
            p.numel() * p.element_size() for part in (self.body, self.locate) for p in part.parameters()
        )

    @torch.inference_mode()
    def __call__(self, data):
        x = torch.as_tensor(data, device=self.device).to(self.dtype) / 255.0
        z = self.body(x.unsqueeze(1))
        return self.locate(z).squeeze(2).transpose(1, 2).float(), z.squeeze(2).transpose(1, 2)


def logits(net, x, marks, sizes):
    """Run ordinary visual attention on an already projected page."""
    encoder = net.encoder
    b, t, d = x.shape
    if d != encoder.cfg.channels or marks.shape != (b, t, CHANNELS):
        raise ValueError("Provide one projected image and one layout vector at each site")
    src, role, live, dst, valid = frame(sizes, t, STRIDE)
    physical = role[..., None] == GLYPH
    opt = torch.where(physical, pick(x, src), encoder.special(role).to(x.dtype))
    aux = pick(marks, src).masked_fill(~physical, 0)
    z = opt + net.early(aux).to(opt.dtype)
    h = z.view(b, z.size(1) // STRIDE, -1)
    angles = encoder.angle[:, :, : h.size(1)]
    attend = live.reshape(b, -1, STRIDE).any(-1)[:, None, None, :]
    for j in STEPS:
        h = encoder.layers[j](h, angles, attend)
    split = encoder.separate(encoder.finish(h)).view(b, z.size(1), -1)
    y = pick(encoder.out(split + encoder.skip(z)), dst) + net.late(marks)
    for block in net.blocks:
        y = block(y, net.phase[:, :, :t], valid[:, None, None, :])
    return net.answer(y.masked_fill(~valid[..., None], 0), sizes)


def decision(net, x, marks, sizes):
    value = logits(net, x, marks, sizes)
    prob, idx = value.float().softmax(-1).max(-1)
    return torch.stack([idx.float(), prob], -1)


@dataclass
class Replay:
    graph: torch.cuda.CUDAGraph
    x: torch.Tensor
    layout: torch.Tensor
    sizes: torch.Tensor
    answer: torch.Tensor


class Attention:
    """Bounded shape-specialized executions. No previous page is a cache key.

    Calls on one instance are serial. CUDA replays overwrite all live positions.
    Positions outside the new request are masked, and cleared on every call.
    """

    def __init__(self, net, *, capture=False):
        self.net = net
        self.device = next(net.parameters()).device
        if net.training or any(p.requires_grad for p in net.parameters()):
            raise ValueError("Use a frozen reader")
        if capture and self.device.type != "cuda":
            raise ValueError("CUDA graphs need a CUDA model")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.captured = {}
        if capture:
            with torch.cuda.device(self.device), torch.inference_mode():
                start = torch.cuda.current_stream()
                lane = torch.cuda.Stream()
                lane.wait_stream(start)
                with torch.cuda.stream(lane):
                    for n in BUCKETS:
                        self.captured[n] = self._record(n, lane)
                start.wait_stream(lane)

    def _read(self, x, layout, sizes):
        with torch.autocast("cuda", enabled=self.device.type == "cuda", dtype=torch.bfloat16):
            return decision(self.net, x, layout, sizes)

    def _record(self, n, lane):
        x = torch.zeros((1, n, 128), dtype=self.dtype, device=self.device)
        layout = torch.zeros((1, n, CHANNELS), device=self.device)
        sizes = torch.tensor([[1, n - 1]], device=self.device)
        for _ in range(3):
            self._read(x, layout, sizes)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=lane):
            answer = self._read(x, layout, sizes)
        return Replay(graph, x, layout, sizes, answer)

    @torch.inference_mode()
    def __call__(self, x, marks, m):
        n = x.shape[0]
        if not 0 < m < n <= MAX_CELLS or marks.shape != (n, CHANNELS):
            raise ValueError("Full request must fit the reading window")
        v = torch.as_tensor(marks, dtype=torch.float32, device=self.device)
        sizes = torch.tensor([[m, n - m]], dtype=torch.int64, device=self.device)
        if self.captured:
            r = self.captured[next(k for k in BUCKETS if k >= n)]
            r.x[0, :n].copy_(x)
            r.x[0, n:].zero_()
            r.layout[0, :n].copy_(v)
            r.layout[0, n:].zero_()
            r.sizes.copy_(sizes)
            r.graph.replay()
            result = r.answer
        else:
            result = self._read(x[None].to(self.dtype), v[None], sizes)
        code, p = result[0].tolist()
        a, width = divmod(int(code), INTERVAL)
        if not m <= a < a + width + 1 <= n or not 0 <= p <= 1:
            raise ArithmeticError("Invalid interval decision")
        return a - m, a + width + 1 - m, p
