"""Fixed-width optical lookup. A result is a row of a caller-owned alphabet."""

from __future__ import annotations

import torch
from torch.nn import functional as F


class Lookup:
    """Compile a frozen uint8 ink encoder and a unit-vector gallery.

    The callback takes (batch,height,width) masks and returns one floating
    vector per mask. All tensors stay on the gallery's device. The callback
    must give finite results, operate independently across rows, avoid state
    updates and support graph capture when enabled. Changing weights, gallery,
    precision or centering requires a new instance. Feed nonblank marks only.
    This low-level interface always gives a nearest row, even for unknown
    marks. Retain the ink for display or when lookup is inappropriate.

    One caller, on the stream used for construction. Padding in the last batch
    never escapes into the returned tensor. Each result owns its storage.
    """

    @torch.inference_mode()
    def __init__(self, encoder, keys, *, batch=256, shape=(32, 32), center=None, graph=False):
        if (
            not isinstance(batch, int)
            or isinstance(batch, bool)
            or batch < 1
            or len(shape) != 2
            or any(not isinstance(j, int) or isinstance(j, bool) or j < 1 for j in shape)
        ):
            raise ValueError("positive batch and image dimensions required")
        if (
            not isinstance(keys, torch.Tensor)
            or keys.ndim != 2
            or not keys.numel()
            or keys.dtype != torch.float32
        ):
            raise ValueError("expected nonempty float32 gallery")
        if not torch.allclose(keys.norm(dim=1), keys.new_ones(len(keys)), atol=1e-4, rtol=0):
            raise ValueError("expected unit-norm gallery")
        if center is not None and (
            not isinstance(center, torch.Tensor)
            or center.shape != (1, keys.shape[1])
            or center.dtype != keys.dtype
            or center.device != keys.device
            or not bool(center.isfinite().all())
        ):
            raise ValueError("expected a finite center on the gallery device")
        if graph and not keys.is_cuda:
            raise ValueError("graph capture requires a CUDA gallery")
        self._stream = torch.cuda.current_stream(keys.device) if keys.is_cuda else None
        self._keys = keys.detach().clone(memory_format=torch.contiguous_format)
        self._encoder = encoder
        self._center = center.detach().clone() if center is not None else None
        self._input = keys.new_zeros((batch, *shape), dtype=torch.uint8)
        self._graph = None
        if graph:
            with torch.cuda.device(keys.device):
                side = torch.cuda.Stream(device=keys.device)
                side.wait_stream(self._stream)
                with torch.cuda.stream(side):
                    for _ in range(3):
                        self._infer()
                side.synchronize()
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph, stream=side):
                    self._rows = self._infer()
                self._stream.wait_stream(side)

    def _infer(self):
        x = self._encoder(self._input)
        if (
            x.shape != (len(self._input), self._keys.shape[1])
            or not x.is_floating_point()
            or x.device != self._input.device
        ):
            raise ValueError("wrong optical output shape, device or type")
        with torch.autocast(device_type=x.device.type, enabled=False):
            v = x.float()
            if self._center is not None:
                v = v - self._center
            # max returns the first occurrence, unlike topk with k=1.
            return (F.normalize(v, dim=1) @ self._keys.T).max(dim=1).indices

    @torch.inference_mode()
    def __call__(self, masks):
        buf = self._input
        if (
            not isinstance(masks, torch.Tensor)
            or masks.ndim != 3
            or masks.dtype != torch.uint8
            or masks.shape[1:] != buf.shape[1:]
            or masks.device != buf.device
        ):
            raise ValueError("expected optical masks on the gallery device")
        if self._stream is not None and self._stream != torch.cuda.current_stream(buf.device):
            raise ValueError("use the stream that created the lookup")
        out = buf.new_empty((len(masks),), dtype=torch.int64)
        width = len(buf)
        for i in range(0, len(masks), width):
            chunk = masks[i : i + width]
            n = len(chunk)
            buf[:n].copy_(chunk)
            if n < width:
                buf[n:].zero_()
            if self._graph is None:
                rows = self._infer()
            else:
                self._graph.replay()
                rows = self._rows
            out[i : i + n].copy_(rows[:n])
        return out
