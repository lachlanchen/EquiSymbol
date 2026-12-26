"""Continue image-conditioned turns using one fixed recurrent program.

The complete prompt is evaluated by the actual reader. Only appending one
already displayed decision is captured. No generated surface, visual header,
conversation handle or image layer appears in the captured graph.
"""

from __future__ import annotations
from threading import Lock
from importlib.metadata import version

import torch

from . import continuous, flow, session, surface
from . import sightline_session as speech

BLOCK = 128
MAX = speech.CAPACITY + 512
SUPPORTED = ("original", "level", "detail")


def bucket(n):
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX:
        raise ValueError("Continuation position outside the supported table")
    return ((n - 1) // BLOCK + 1) * BLOCK


def stamp(net):
    modules = tuple(net.model.language_model.modules()) + tuple(net.lm_head.modules())
    if net.training or any(
        m.training or m._forward_hooks or m._forward_pre_hooks for m in modules
    ):
        raise RuntimeError("The recurrent part of this model is no longer fixed")
    values = tuple(net.model.language_model.parameters()) + tuple(
        net.lm_head.parameters()
    )
    if any(p.requires_grad for p in values):
        raise RuntimeError("Fix the writer weights before recording")
    return tuple(
        (id(p), p.data_ptr(), None if p.is_inference() else p._version) for p in values
    )


def validate(net):
    text = net.model.language_model
    cfg = text.config
    device = net.model.device
    if (
        cfg._attn_implementation != "sdpa"
        or net.lm_head.weight.size(0) != surface.SIZE
        or text.embed_tokens.weight.size(0) != surface.SIZE
        or any(layer.self_attn.layer_idx != k for k, layer in enumerate(text.layers))
    ):
        raise ValueError("Use the unpadded single-reader SDPA model")
    if device.type == "cuda":
        if (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            len(text.layers),
            text.layers[0].self_attn.head_dim,
            cfg.hidden_size,
        ) != (32, 8, 36, 128, 4096):
            raise ValueError("Expected the validated 8B model")
        if (
            version("torch") != "2.11.0"
            or version("transformers") != "4.57.6"
            or torch.cuda.get_device_name(device) != "NVIDIA GeForce RTX 4090 D"
            or text.embed_tokens.weight.dtype != torch.bfloat16
            or net.lm_head.weight.dtype != torch.bfloat16
            or text.embed_tokens.weight.data_ptr() == net.lm_head.weight.data_ptr()
        ):
            raise ValueError(
                "This recording uses the measured 4090 D and BF16 software stack"
            )


class Workspace:
    """One repository of captured launches with exclusive access to scratch memory."""

    @torch.inference_mode()
    def __init__(self, net):
        validate(net)
        self.net = net
        m = net.model.language_model
        self.origin = stamp(net)
        self.device = net.model.device
        self.shape = (m.config.num_key_value_heads, m.layers[0].self_attn.head_dim)
        self.depth = len(m.layers)
        self.dtype = m.embed_tokens.weight.dtype
        self.slots = torch.zeros(
            self.depth, 2, MAX, *self.shape, device=self.device, dtype=self.dtype
        )
        self.pos = torch.zeros((3, 1, 1), device=self.device, dtype=torch.long)
        self.code = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.slot = torch.zeros((1,), device=self.device, dtype=torch.long)
        self.ones = torch.tensor([0, 1], device=self.device, dtype=torch.int32)
        self.lengths = self.ones.clone()
        self.n = 0
        self._lock = Lock()
        self.programs = {}
        if self.device.type == "cuda":
            self._capture()

    def _capture(self):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for cap in range(BLOCK, MAX + 1, BLOCK):
                self._indices(cap)
                for _ in range(3 if cap == BLOCK else 1):
                    self._execute(cap)
                stream.synchronize()
                program = torch.cuda.CUDAGraph()
                program.capture_begin()
                try:
                    decision = self._execute(cap)
                finally:
                    program.capture_end()
                self.programs[cap] = (program, decision)
                program.replay()
            self.pos.zero_()
        stream.synchronize()

    def _indices(self, n):
        cap = bucket(n)
        self.slot.fill_(n - 1)
        self.lengths[1:].fill_(n)
        return cap

    def _execute(self, cap):
        trunk = self.net.model.language_model
        self.pos.add_(1)
        state = trunk.embed_tokens(self.code)
        angle = trunk.rotary_emb(state, self.pos)
        for i, layer in enumerate(trunk.layers):
            q, k, v = flow.split(layer, state, angle)
            keys, values = self.slots[i, :, :cap].unbind()
            keys.index_copy_(0, self.slot, k[0].transpose(0, 1))
            values.index_copy_(0, self.slot, v[0].transpose(0, 1))
            a = layer.self_attn
            if state.is_cuda:
                block = continuous.variable(
                    q, keys, values, self.ones, self.lengths, a.scaling
                )
            else:
                from transformers.integrations.sdpa_attention import (
                    sdpa_attention_forward,
                )

                data = [
                    u[: self.n].transpose(0, 1).contiguous().unsqueeze(0)
                    for u in (keys, values)
                ]
                raw, _ = sdpa_attention_forward(
                    a, q, *data, None, dropout=0.0, scaling=a.scaling
                )
                block = raw.reshape(1, 1, -1).contiguous()
            state = flow.join(layer, state, block)
        # Untied transform on this reader. Tying these weights silently
        # changes the visual replies even if hidden states compare exactly.
        scores = self.net.lm_head(trunk.norm(state)[:, -1])
        return flow.reduce(scores.float())

    def _begin(self, cache, pos):
        n = cache.get_seq_length()
        if not (
            0 < n <= speech.CAPACITY
            and len(cache.layers) == self.depth
            and tuple(pos.shape) == (3, 1, 1)
        ):
            raise ValueError("Invalid live history")
        for i, layer in enumerate(cache.layers):
            for j, data in enumerate((layer.keys, layer.values)):
                if (
                    tuple(data.shape) != (1, self.shape[0], n, self.shape[1])
                    or data.dtype != self.dtype
                    or data.device != self.device
                ):
                    raise ValueError("Incompatible live cache")
                self.slots[i, j, :n].copy_(data[0].transpose(0, 1))
        self.n = n
        self.pos.copy_(pos)

    def _append(self, address):
        if self.n == 0:
            raise RuntimeError("No live prefix")
        cap = self._indices(self.n + 1)
        self.n += 1
        self.code.fill_(address)
        if self.device.type != "cuda":
            return self._execute(cap)
        program, choice = self.programs[cap]
        program.replay()
        return choice

    def _export(self, cache):
        old = cache.get_seq_length()
        if not 0 < old < self.n <= speech.CAPACITY:
            raise ValueError("Invalid saved suffix")
        ptr = self.slots.untyped_storage().data_ptr()
        for i in range(self.depth):
            k, v = self.slots[i, :, old : self.n].transpose(1, 2).unbind()
            private = cache.update(k.unsqueeze(0), v.unsqueeze(0), i)
            if any(
                x.untyped_storage().data_ptr() == ptr or x.size(-2) != self.n
                for x in private
            ):
                raise ArithmeticError(
                    "A conversation retained a view into shared storage"
                )

    @torch.inference_mode()
    def compose(
        self,
        net,
        target,
        previous,
        limit,
        on_mark=None,
        *,
        inspect=None,
        intervene=None,
    ):
        """Import one prefix and return a private cache suitable for speech.extend."""
        if (
            net is not self.net
            or not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 512
            or not 1 <= len(target.ids) <= speech.CAPACITY
        ):
            raise ValueError("Unexpected reader, prefix or response budget")
        if not self._lock.acquire(False):
            raise RuntimeError("The writing program is already in use")
        try:
            if stamp(net) != self.origin:
                raise RuntimeError("Recurrent weights changed")
            args = session.input_step(net.model, target, previous)
            cache = previous.attach(target) if previous is not None else None
            pen = flow.Pen(before_feedback=on_mark, intervene=intervene)
            output = net.model(**args, use_cache=True, past_key_values=cache)
            cache = output.past_key_values
            choice = flow.reduce(net.lm_head(output.last_hidden_state[:, -1]).float())
            del output
            for i in range(limit):
                if inspect is not None:
                    inspect(i, choice.scores.clone())
                code = pen.step(choice)
                if pen.closed or i + 1 == limit:
                    break
                if i == 0:
                    self._begin(cache, args["position_ids"][1:, :, -1:])
                choice = self._append(code)
            answer = pen.finish()
            if (
                answer.complete
                and len(answer.feedback) > 1
                and len(target.ids) + len(answer.feedback) <= speech.CAPACITY
            ):
                self._export(cache)
            if stamp(net) != self.origin:
                raise RuntimeError("Shared weights changed during a reply")
            return answer, speech.saved(target, answer, cache)
        finally:
            try:
                if self.device.type == "cuda":
                    # Also retire pending work if a callback cancelled this turn.
                    torch.cuda.current_stream(self.device).synchronize()
            finally:
                self.n = 0
                self._lock.release()
