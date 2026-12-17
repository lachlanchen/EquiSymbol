"""Serial inference from a visual field to the two selected physical addresses."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from .phrase_reader import Field, Reader
from .phrase_runs import Lexicon, WIDTH, LIMIT

# Every entry is a pair (glyph width, run width). No run is truncated.
BUCKETS = ((320, 160), (512, 256), (768, 320), (960, 384), (960, 512), (960, 704), (960, WIDTH))


def layout(n, p):
    if not (1 < n <= LIMIT and 6 <= p <= min(n + 6, WIDTH)):
        raise ValueError("Need two fields with all group addresses")
    return next((t, v) for t, v in BUCKETS if t >= n and v >= p)


@dataclass
class Replay:
    graph: torch.cuda.CUDAGraph
    inputs: Field
    result: torch.Tensor


class Execution:
    """No cached answer, context or per-document state across requests."""

    @torch.inference_mode()
    def __init__(self, net: Reader, lexicon: Lexicon, *, capture=False):
        self.net = net
        self.lexicon = lexicon
        self.device = next(net.parameters()).device
        if net.training or len(net.extra) or any(p.requires_grad for p in net.parameters()):
            raise ValueError("Expected frozen six-layer reader")
        if len(net.book.codes) != len(lexicon.scores):
            raise ValueError("The phrase table and the reader use different addresses")
        self.buffers = {}
        self.last_layout = None
        self.bytes = lexicon.bytes
        if capture:
            if self.device.type != "cuda":
                raise ValueError("Use CUDA to record inference")
            with torch.cuda.device(self.device):
                current = torch.cuda.current_stream()
                lane = torch.cuda.Stream()
                lane.wait_stream(current)
                with torch.cuda.stream(lane):
                    for t, v in BUCKETS:
                        replay = self._record(t, v, lane)
                        self.buffers[t, v] = replay
                        self.bytes += sum(
                            x.numel() * x.element_size() for x in (*replay.inputs, replay.result)
                        )
                current.wait_stream(lane)

    def _read(self, field):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            score = self.net(field)
        best = score.argmax(dim=1, keepdim=True)
        prob = (score.gather(1, best) - score.logsumexp(-1, keepdim=True)).exp()
        return torch.cat([best.float(), prob], 1).flatten()

    def _record(self, t, p, lane):
        device = self.device
        data = Field(
            torch.zeros((1, p), dtype=torch.long, device=device),
            torch.zeros((1, t), dtype=torch.long, device=device),
            torch.zeros((1, t, 384), device=device),
            torch.zeros((1, t, 18), device=device),
            torch.tensor([[1, t - 1]], device=device),
        )
        for _ in range(3):
            self._read(data)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=lane):
            answer = self._read(data)
        return Replay(graph, data, answer)

    @torch.inference_mode()
    def __call__(self, keys, rows, details, q):
        n = len(keys)
        if (
            not 1 <= q < n <= LIMIT
            or rows.shape != (n, 384)
            or details.shape != (n, 18)
            or rows.device != self.device
        ):
            raise ValueError("Incomplete optical record")
        group = self.lexicon.group(keys, [[q, n - q]])
        length = int(group.lengths[0])
        self.last_layout = (n, length)
        words = group.words[0, :length].astype("i4")
        owners = group.owners.astype("i4")
        # One small contiguous copy of the variable-length visual metadata.
        values = np.empty(2 + length + n + 18 * n, np.float32)
        values[:2] = q, n - q
        values[2 : 2 + length] = words
        values[2 + length : 2 + length + n] = owners
        values[2 + length + n :] = details.reshape(-1)
        parts = torch.as_tensor(values, device=self.device).split((2, length, n, 18 * n))
        sizes, tokens, marks = (v.long()[None, :] for v in parts[:3])
        detail = parts[-1].view(1, n, 18)
        if self.buffers:
            replay = self.buffers[layout(n, length)]
            data = replay.inputs
            data.words[:, :length].copy_(tokens)
            data.words[:, length:].fill_(1)
            data.marks[:, :n].copy_(marks)
            data.marks[:, n:].zero_()
            data.optics[0, :n].copy_(rows)
            data.optics[:, n:].zero_()
            data.layout[:, :n].copy_(detail)
            data.layout[:, n:].zero_()
            data.sizes.copy_(sizes)
            replay.graph.replay()
            result = replay.result
        else:
            result = self._read(Field(tokens, marks, rows[None], detail, sizes))
        address, prob = result.tolist()
        a, w = divmod(int(address), 96)
        if not q <= a < a + w + 1 <= n or not 0.0 < prob <= 1.00001:
            raise ArithmeticError("Invalid visual interval")
        return a - q, a + w + 1 - q, float(prob), length
