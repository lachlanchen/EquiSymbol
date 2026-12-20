"""Interactive GPU replay for the unpadded, one-request, visible writer.

Transformations between attention calls have a fixed shape. The calls themselves
still use the original variable-length cache and actual sequence length. The
reader retains only one immutable weight configuration per captured program.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radial.stream_folio import Folio
from . import session as s, surface, network, prompt


@dataclass(frozen=True)
class Decision:
    scores: torch.Tensor
    maximum: torch.Tensor


def reduce(scores):
    """Earliest legal maximum in the same order as the visual alphabet."""
    if scores.shape != (1, surface.SIZE) or not scores.is_floating_point():
        raise ValueError("Expected the model score table for one line")
    # Assemble the exact legal support. The two terminal indices are not adjacent.
    z = scores[0]
    first, second = surface.STOPS
    legal = torch.cat(
        (z[: surface.CONTENT], z[first : first + 1], z[second : second + 1])
    )
    level, position = legal.max(dim=0)
    ties = (legal == level).sum(dtype=torch.long)
    present = torch.where(torch.isfinite(level), ties, -1)
    return Decision(scores, torch.stack((position, present)))


class Pen(surface.Surface):
    """Draw from the surviving path. Surface.step still reads the ink back."""

    def propose(self, value):
        if not isinstance(value, Decision):
            return super().propose(value)
        rank, number = value.maximum.cpu().tolist()
        if number <= 0 or self.intervene is not None:
            return super().propose(value.scores[0].float().cpu().numpy())
        cursor = int(self.index.offset[rank])
        cells = []
        while True:
            edge = self.book.edge(int(self.index.path[cursor]))
            if edge.boundary is not None:
                return surface.Stroke(Folio(tuple(cells)), edge.boundary, number)
            cells.append(edge.cell)
            cursor += 1


def split(layer, state, angle):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

    values = layer.input_layernorm(state)
    a = layer.self_attn
    shape = (*state.shape[:-1], -1, a.head_dim)
    q = a.q_norm(a.q_proj(values).view(shape)).transpose(1, 2)
    k = a.k_norm(a.k_proj(values).view(shape)).transpose(1, 2)
    v = a.v_proj(values).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *angle)
    return q, k, v


def join(layer, previous, observed):
    h = previous + layer.self_attn.o_proj(observed)
    return h + layer.mlp(layer.post_attention_layernorm(h))


def attend(layer, parts, cache):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    q, k, v = parts
    att = layer.self_attn
    k, v = cache.update(k, v, att.layer_idx)
    block, _ = sdpa_attention_forward(
        att, q, k, v, None, dropout=0.0, scaling=att.scaling
    )
    return block.reshape(1, 1, -1).contiguous()


def last(trunk, state):
    hidden = trunk.language_model.norm(state)
    return reduce(network.projector(trunk, hidden[:, -1]).float())


def direct(trunk, token, pos, cache):
    """Uncaptured equivalent of one continuation step for CPU checks."""
    m = trunk.language_model
    x = m.embed_tokens(token)
    theta = m.rotary_emb(x, pos)
    for layer in m.layers:
        x = join(layer, x, attend(layer, split(layer, x, theta), cache))
    return last(trunk, x)


class Program:
    """Shared workspaces, never shared dialogue. Hold Model.lock when running."""

    def __init__(self, trunk):
        self.trunk = trunk
        self.token = torch.zeros((1, 1), device=trunk.device, dtype=torch.long)
        self.pos = torch.zeros((3, 1, 1), device=trunk.device, dtype=torch.long)
        self.parts = []
        self.static = []
        self.buffers = []
        self.graphs = []
        self.decision = None
        if trunk.device.type != "cuda":
            return
        m = trunk.language_model
        stream = torch.cuda.Stream(device=trunk.device)
        stream.wait_stream(torch.cuda.current_stream(trunk.device))
        # No graph ever captures the prompt, an attention call or its growing cache.
        with torch.cuda.stream(stream):

            def record(fn):
                for _ in range(3):
                    fn()
                graph = torch.cuda.CUDAGraph()
                stream.synchronize()
                graph.capture_begin()
                try:
                    result = fn()
                finally:
                    graph.capture_end()
                graph.replay()
                self.static.append(result)
                self.graphs.append(graph)
                return result

            def first():
                state = m.embed_tokens(self.token)
                theta = m.rotary_emb(state, self.pos)
                return state, theta, split(m.layers[0], state, theta)

            x, theta, qkv = record(first)
            self.parts.append(qkv)
            for i, layer in enumerate(m.layers):
                block = torch.zeros_like(x)
                self.buffers.append(block)

                def body(x=x, layer=layer, block=block, i=i):
                    y = join(layer, x, block)
                    if i + 1 == len(m.layers):
                        return y, last(trunk, y)
                    return y, split(m.layers[i + 1], y, theta)

                x, values = record(body)
                if i + 1 == len(m.layers):
                    self.decision = values
                else:
                    self.parts.append(values)
        stream.synchronize()

    def __call__(self, cache, code):
        self.token.fill_(code)
        self.pos.add_(1)
        if not self.graphs:
            return direct(self.trunk, self.token, self.pos, cache)
        self.graphs[0].replay()
        for layer, parts, buffer, finish in zip(
            self.trunk.language_model.layers,
            self.parts,
            self.buffers,
            self.graphs[1:],
            strict=True,
        ):
            buffer.copy_(attend(layer, parts, cache))
            finish.replay()
        return self.decision


class Reader(s.Model):
    """One fixed reader. Tabs share its lock, model and program, never the keys."""

    @torch.inference_mode()
    def __init__(self, ordinary):
        if type(ordinary) is not s.Model:
            raise ValueError("Wrap one ordinary writer with fixed weights")
        trunk = ordinary.trunk
        m = trunk.language_model
        if (
            m.config._attn_implementation != "sdpa"
            or m.embed_tokens.weight.size(0) != surface.SIZE
            or any(layer.self_attn.layer_idx != j for j, layer in enumerate(m.layers))
        ):
            raise ValueError("This writer needs the original SDPA text stack")
        super().__init__(
            ordinary.proc,
            trunk,
            ordinary.detector,
            delta=ordinary.delta,
            name=ordinary.name,
            locator=ordinary.locator,
        )
        self.lock = ordinary.lock
        self.about = dict(
            getattr(ordinary, "about", {}),
            continuation="segmented CUDA"
            if trunk.device.type == "cuda"
            else "unfused CPU",
            decision_bytes=16,
        )
        self._trunk = trunk
        self._update = ordinary.delta
        self._device = trunk.device
        with self.lock, self.enabled():
            self.program = Program(trunk)
        self._running = False

    def stream(self, page=None, *, reuse=True):
        if (
            self.trunk is not self._trunk
            or self.delta is not self._update
            or self.trunk.device != self._device
        ):
            raise ValueError("Recreate the program after a change of reader")
        return Line(self, page, reuse=reuse)


class Line(s.Session):
    def _generate(self, target, past, limit, callback, intervene, inspect):
        if intervene is not None or self.model._running:
            return super()._generate(target, past, limit, callback, intervene, inspect)
        self.model._running = True
        try:
            return self._draw(target, past, limit, callback, inspect)
        finally:
            self.model._running = False

    def _draw(self, target, past, limit, callback, inspect):
        program = self.model.program
        trunk = self.model.trunk
        step = s.input_step(trunk, target, past)
        cache = past.attach(target) if past is not None else None
        pen = Pen(before_feedback=callback)
        out = trunk(**step, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        # Reproduce the original increment of all spatial RoPE components.
        program.pos.copy_(step["position_ids"][1:, :, -1:])
        choice = reduce(network.projector(trunk, out.last_hidden_state[:, -1]).float())
        del out
        for t in range(limit):
            if inspect is not None:
                inspect(t, choice.scores.clone())
            code = pen.step(choice)
            if pen.closed or t + 1 == limit:
                break
            choice = program(cache, code)
        answer = pen.finish()
        ready = None
        if (
            answer.complete
            and len(target.ids) + len(answer.feedback) <= prompt.MAX_PREFIX
        ):
            active = prompt.Prompt(target.ids + answer.feedback[:-1], target.planes)
            if len(active.ids) != cache.get_seq_length():
                raise ArithmeticError("Replay crossed the unconsumed position")
            ready = s.Past(active, cache if self.reuse else None)
        return answer, ready
