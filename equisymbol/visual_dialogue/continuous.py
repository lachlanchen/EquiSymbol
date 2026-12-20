"""Unpadded single-user visual writing with one CUDA graph per length bucket.

This implementation is specialized for the Qwen3-VL 2B BF16 service and the
PyTorch build measured in continuous-ink. The public image pass and the visible
mark interpreter remain outside the graph.
"""

from __future__ import annotations

import torch

from . import flow, network, prompt, session, surface

BLOCK = 128
CAPACITY = prompt.MAX_PREFIX + 1024


def ceiling(n):
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= CAPACITY:
        raise ValueError("Length outside the continuation workspace")
    return BLOCK * ((n - 1) // BLOCK + 1)


def variable(q, k, v, q_lengths, k_lengths, scale):
    """B=1, one query. The final key length is on device, not the allocated extent."""
    y = torch.ops.aten._flash_attention_forward.default(
        q.reshape(1, q.shape[1], q.shape[-1]),
        k,
        v,
        q_lengths,
        k_lengths,
        1,
        k.shape[0],
        0.0,
        False,
        False,
        scale=scale,
    )[0]
    return y.reshape(1, 1, -1).contiguous()


class Storage:
    """Only slots [0, n) may participate. No live histories alias these rows."""

    def __init__(self, trunk):
        self.trunk = trunk
        m = trunk.language_model
        c = m.config
        heads, width = c.num_key_value_heads, m.layers[0].self_attn.head_dim
        self.device = trunk.device
        self.dtype = m.embed_tokens.weight.dtype
        self.depth = len(m.layers)
        self.shape = (heads, width)
        self.slots = torch.zeros(
            (self.depth, 2, CAPACITY, heads, width),
            device=self.device,
            dtype=self.dtype,
        )
        self.pos = torch.zeros((3, 1, 1), device=self.device, dtype=torch.long)
        self.token = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.slot = torch.zeros((1,), device=self.device, dtype=torch.long)
        self.q_lengths = torch.tensor([0, 1], device=self.device, dtype=torch.int32)
        self.k_lengths = self.q_lengths.clone()
        self.n = 0

    def begin(self, cache, pos):
        n = cache.get_seq_length()
        if not 0 < n <= prompt.MAX_PREFIX or len(cache.layers) != self.depth:
            raise ValueError("Unexpected visual prefix")
        if tuple(pos.shape) != (3, 1, 1):
            raise ValueError("Expected final M-RoPE position")
        for i, layer in enumerate(cache.layers):
            for j, data in enumerate((layer.keys, layer.values)):
                if (
                    tuple(data.shape) != (1, self.shape[0], n, self.shape[1])
                    or data.dtype != self.dtype
                    or data.device != self.device
                ):
                    raise ValueError("Incompatible prefix cache")
                self.slots[i, j, :n].copy_(data[0].transpose(0, 1))
        self.n = n
        self.pos.copy_(pos)

    def retain(self, cache):
        # Append only the new tail into a private DynamicCache. DynamicLayer
        # copies via cat. Refuse a backend retaining a view into this workspace.
        start = cache.get_seq_length()
        if not 0 < start <= self.n <= prompt.MAX_PREFIX:
            raise ValueError("Invalid conversation history")
        if start == self.n:
            return
        ptr = self.slots.untyped_storage().data_ptr()
        for i in range(self.depth):
            k, v = self.slots[i, :, start : self.n].transpose(1, 2).unbind()
            keys, values = cache.update(k.unsqueeze(0), v.unsqueeze(0), i)
            if any(
                x.untyped_storage().data_ptr() == ptr or x.shape[-2] != self.n
                for x in (keys, values)
            ):
                raise ArithmeticError("An attention history crossed its turn")

    def base(self, n):
        # Host n includes the item about to be written. Both device indices
        # derive from the same checked number. There is no device-to-host read.
        cap = ceiling(n)
        self.slot.fill_(n - 1)
        self.k_lengths[1:].fill_(n)
        return cap

    def execute(self, cap):
        m = self.trunk.language_model
        self.pos.add_(1)
        x = m.embed_tokens(self.token)
        theta = m.rotary_emb(x, self.pos)
        for i, layer in enumerate(m.layers):
            q, k, v = flow.split(layer, x, theta)
            keys, values = self.slots[i, :, :cap].unbind()
            keys.index_copy_(0, self.slot, k[0].transpose(0, 1))
            values.index_copy_(0, self.slot, v[0].transpose(0, 1))
            a = layer.self_attn
            if x.is_cuda:
                observed = variable(
                    q, keys, values, self.q_lengths, self.k_lengths, a.scaling
                )
            else:
                # CPU implementation tests the storage, numerical support,
                # feedback and cache lifecycle on a small real transformer.
                from transformers.integrations.sdpa_attention import (
                    sdpa_attention_forward,
                )

                pair = [
                    y[: self.n].transpose(0, 1).contiguous().unsqueeze(0)
                    for y in (keys, values)
                ]
                block, _ = sdpa_attention_forward(
                    a, q, *pair, None, dropout=0.0, scaling=a.scaling
                )
                observed = block.reshape(1, 1, -1).contiguous()
            x = flow.join(layer, x, observed)
        return flow.last(self.trunk, x)


class Program(Storage):
    def __init__(self, trunk):
        super().__init__(trunk)
        self.graphs = {}
        if self.device.type != "cuda":
            return
        if (
            self.shape != (8, 128)
            or self.depth != 28
            or self.dtype != torch.bfloat16
            or trunk.language_model.config.num_attention_heads != 16
        ):
            raise ValueError("Use the measured 2B BF16 reader for full replay")
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for cap in range(BLOCK, CAPACITY + 1, BLOCK):
                self.base(cap)
                for _ in range(3 if cap == BLOCK else 1):
                    self.execute(cap)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                try:
                    decision = self.execute(cap)
                finally:
                    graph.capture_end()
                self.graphs[cap] = graph, decision
                graph.replay()
            self.pos.zero_()
        stream.synchronize()

    def __call__(self, code):
        if self.n < 1:
            raise RuntimeError("Import the current prefix before continuing")
        cap = self.base(self.n + 1)
        self.n += 1
        self.token.fill_(code)
        if self.device.type != "cuda":
            return self.execute(cap)
        graph, decision = self.graphs[cap]
        graph.replay()
        return decision


class Reader(session.Model):
    @torch.inference_mode()
    def __init__(self, ordinary):
        if type(ordinary) is not session.Model:
            raise ValueError("Wrap one ordinary fixed reader")
        trunk = ordinary.trunk
        m = trunk.language_model
        if (
            m.config._attn_implementation != "sdpa"
            or m.embed_tokens.weight.size(0) != surface.SIZE
            or any(layer.self_attn.layer_idx != i for i, layer in enumerate(m.layers))
        ):
            raise ValueError("Unexpected text model")
        super().__init__(
            ordinary.proc,
            trunk,
            ordinary.detector,
            delta=ordinary.delta,
            name=ordinary.name,
            locator=ordinary.locator,
        )
        self.lock = ordinary.lock
        self._trunk = trunk
        self._device = trunk.device
        self._update = ordinary.delta
        self._running = False
        with self.lock, self.enabled():
            self.program = Program(trunk)
        self.about = dict(
            getattr(ordinary, "about", {}),
            continuation="full-step CUDA"
            if trunk.device.type == "cuda"
            else "unfused CPU",
            workspace_bytes=self.program.slots.nbytes,
            decision_bytes=16,
        )

    def stream(self, page=None, *, reuse=True):
        if (
            self.trunk is not self._trunk
            or self.delta is not self._update
            or self._device != self.trunk.device
        ):
            raise ValueError("The compiled reader has changed")
        return Line(self, page, reuse=reuse)


class Line(flow.Line):
    """Reuse the same intervention path and model lock as segmented execution."""

    def _draw(self, target, past, limit, callback, inspect):
        trunk = self.model.trunk
        program = self.model.program
        step = session.input_step(trunk, target, past)
        cache = past.attach(target) if past is not None else None
        pen = flow.Pen(before_feedback=callback)
        out = trunk(**step, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        choice = flow.reduce(
            network.projector(trunk, out.last_hidden_state[:, -1]).float()
        )
        del out
        for i in range(limit):
            if inspect is not None:
                inspect(i, choice.scores.clone())
            code = pen.step(choice)
            if pen.closed or i + 1 == limit:
                break
            if not i:
                program.begin(cache, step["position_ids"][1:, :, -1:])
            choice = program(code)
        answer = pen.finish()
        ready = None
        if (
            answer.complete
            and len(target.ids) + len(answer.feedback) <= prompt.MAX_PREFIX
        ):
            active = prompt.Prompt(target.ids + answer.feedback[:-1], target.planes)
            if self.reuse:
                if len(answer.feedback) > 1:
                    program.retain(cache)
                if len(active.ids) != cache.get_seq_length():
                    raise ArithmeticError("Conversation crossed an unread boundary")
            ready = session.Past(active, cache if self.reuse else None)
        return answer, ready
