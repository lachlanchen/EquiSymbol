"""One temporal program for a visual writer. Nothing from an earlier article can be read."""

from __future__ import annotations
from collections import Counter
from copy import copy
from dataclasses import dataclass
from threading import RLock
import torch
from torch.nn import functional as F
from radial import glyph_law as glyph
from radial import stream_visible_reply as body
from radial import stream_visible_steps as steps
from radial import stream_written_page as paper


def drawing(paint, hidden, window=4):
    """Mode among direct pictures and the most likely groups, with an outside bound.

    The caller MUST use the ordinary paint routine if the bound is inconclusive.
    Earlier physical address wins at ties. The group bound and the mixed
    scores share the same unnormalised, shifted log scale.
    """
    if not 1 <= window < paint.groups or hidden.shape != (1, glyph.WIDTH):
        raise ValueError("Need one stroke and a finite group budget")
    root = paint.root(hidden).float() + paint.bias
    init, mark = root[:, : glyph.DIRECT].max(1)
    top, rank = root[:, glyph.DIRECT :].topk(window + 1, sorted=True)
    groups = rank[:, :window]
    local = paint.inside(paint.project(hidden)[:, None, :], groups).log_softmax(-1)
    cost, label = local.max(-1)
    weight = top[:, :window] + cost
    best = torch.maximum(init, weight.amax(1))
    addr = glyph.DIRECT + groups * glyph.FAN + label
    tail = addr.masked_fill(weight != best[:, None], paint.total).amin(1)
    winner = torch.where(init == best, mark, tail)
    return winner, best, top[:, -1]


@dataclass
class Temporal:
    """A fixed set of slots per layer. Only indices through the current mark are visible."""

    position: torch.Tensor
    places: torch.Tensor
    history: tuple
    valid: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    has_cells: torch.Tensor

    @classmethod
    def make(cls, model, source_capacity, actions):
        dev = model.angle.device
        cfg = model.cfg
        if not 1 <= actions <= cfg.groups or not 1 <= source_capacity <= 4096:
            raise ValueError("Outside the trained visual field")

        def matrix(k):
            return torch.zeros(1, cfg.heads, k, cfg.width // cfg.heads, device=dev)

        history = tuple((matrix(actions), matrix(actions)) for _ in model.layers)
        valid = torch.zeros(1, source_capacity, dtype=torch.bool, device=dev)
        valid[:, 0] = True
        return cls(
            torch.zeros(1, dtype=torch.long, device=dev),
            torch.arange(actions, device=dev),
            history,
            valid,
            matrix(source_capacity),
            matrix(source_capacity),
            valid.any(1),
        )

    def begin(self, memory, past=None):
        n = memory.valid.size(1)
        if memory.valid.size(0) != 1 or not 0 < n <= self.valid.size(1):
            raise ValueError("Page does not fit the selected execution")
        self.valid.zero_()
        self.keys.zero_()
        self.values.zero_()
        self.valid[:, :n].copy_(memory.valid)
        self.keys[:, :, :n].copy_(memory.key)
        self.values[:, :, :n].copy_(memory.value)
        self.has_cells.copy_(memory.cells.any(1))
        self.position.zero_()
        # Clear on reuse, even though every spare position is also masked.
        for k, v in self.history:
            k.zero_()
            v.zero_()
        if past is not None:
            used = past[0][0].size(2)
            if not 1 <= used <= len(self.places):
                raise ValueError("Prefix exceeds capacity")
            for group, inputs in zip(self.history, past, strict=True):
                for array, prior in zip(group, inputs, strict=True):
                    if array[:, :, :used].shape != prior.shape:
                        raise ValueError("Incomplete history")
                    array[:, :, :used].copy_(prior)
            self.position.fill_(used)

    def take(self, model, committed):
        """Advance the address after the input, before choosing what to draw."""
        x = model.feedback(committed)
        cs = model.angle.index_select(2, self.position)
        causal = (self.places <= self.position)[None, None, None, :]
        for (ks, vs), block in zip(self.history, model.layers, strict=True):
            q, k, v = block.qkv(block.norm(x)).view(1, 1, 3, block.heads, -1).unbind(2)
            q = body.rotate(q, cs).transpose(1, 2)
            k = body.rotate(k, cs).transpose(1, 2)
            ks.index_copy_(2, self.position, k)
            vs.index_copy_(2, self.position, v.transpose(1, 2))
            y = F.scaled_dot_product_attention(q, ks, vs, attn_mask=causal)
            x = x + block.mix(y.transpose(1, 2).reshape_as(x))
            if block.with_page:
                z = block.query(block.listen(x)).view(1, 1, block.heads, -1).transpose(1, 2)
                u = F.scaled_dot_product_attention(
                    z, self.keys, self.values, attn_mask=self.valid[:, None, None, :]
                )
                x = x + block.combine(u.transpose(1, 2).reshape_as(x))
            a, b = block.gate(block.norm2(x)).chunk(2, -1)
            x = x + block.finish(F.silu(a) * b)
        self.position.add_(1)
        return model.norm(x)

    def tensors(self):
        return (
            self.position,
            self.places,
            self.valid,
            self.keys,
            self.values,
            self.has_cells,
            *(x for t in self.history for x in t),
        )


def advance(canvas, other):
    for a, b in zip(canvas, other, strict=True):
        a.copy_(b)


def fast_step(state, model, canvas):
    """One exact action before painting. A lift and any undecided group require resolution."""
    h = state.take(model, canvas)
    scores = model.choose(h)[:, 0].float()
    scores[:, body.LIFT].masked_fill_(~state.has_cells, -torch.inf)
    mass, op = scores.log_softmax(-1).max(1)
    index, best, outer = drawing(model.paint, model.stroke(h[:, 0]))
    paint = op == body.DRAW
    # This speculative buffer is never consumed until the decision is certified.
    stamps = model.paint.bank.index_select(0, index).masked_fill(~paint[:, None], 0)
    look = (stamps.float() / 255).view(1, 1, 1, body.AREA)
    canvas.ink.copy_(look)
    canvas.width.copy_(paint[:, None])
    canvas.event.copy_(op.masked_fill(paint, body.INK)[:, None])
    valid = torch.isfinite(torch.stack((mass, best, outer), dim=1)).all(1)
    packet = torch.cat((op.float(), mass, best, outer, valid.float(), stamps.flatten().float()))
    return h, packet


def slow_choice(model, memory, h, stamps, canvas):
    """Decide from the actual state and immediately replace any speculative ink."""
    active = torch.ones(1, dtype=torch.bool, device=h.device)
    turn = steps.decide(model, memory, h, active)
    advance(canvas, steps.feed(stamps, turn))
    return steps.collect([turn], 4096)[0].events[0]


class Slot:
    """Mutable state for one source size. Serial use only."""

    @torch.inference_mode()
    def __init__(self, model, source_capacity, actions, *, capture):
        device = model.angle.device
        if model.training or any(
            x.requires_grad or x.dtype != torch.float32 for x in model.parameters()
        ):
            raise ValueError("Use frozen float32 visual weights")
        if not isinstance(model.paint, glyph.Shared) or model.paint.groups <= 4:
            raise ValueError("Only a shared hierarchical pen is supported")
        self.model = model
        self.dev = device
        self.state = Temporal.make(model, source_capacity, actions)
        self.canvas = steps.fresh(1, device)
        self.counts = Counter()
        self.graph = None
        if capture:
            if device.type != "cuda":
                raise ValueError("Capture requires CUDA")
            self.packet = torch.empty(5 + body.AREA, device="cpu", pin_memory=True)
            self.host = self.packet.numpy()

            def run():
                h, report = fast_step(self.state, self.model, self.canvas)
                self.packet.copy_(report, non_blocking=True)
                return h

            with torch.cuda.device(device):
                lane = torch.cuda.Stream()
                main = torch.cuda.current_stream()
                lane.wait_stream(main)
                with torch.cuda.stream(lane):
                    for _ in range(4):
                        self.state.position.zero_()
                        run()
                    self.state.position.zero_()
                lane.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=lane):
                    self.hidden = run()
                main.wait_stream(lane)
                lane.synchronize()
                self.graph = graph

    def ordinary(self, memory, h, stamps):
        self.counts["ordinary"] += 1
        return slow_choice(self.model, memory, h, stamps, self.canvas)

    def take(self, memory, stamps):
        if self.graph is None:
            h, row = fast_step(self.state, self.model, self.canvas)
            result = row.cpu().numpy()
        else:
            self.graph.replay()
            torch.cuda.current_stream(self.dev).synchronize()
            h, result = self.hidden, self.host
        op, value, top, frontier, ok = result[:5]
        if not ok:
            raise ArithmeticError("Nonfinite event")
        verb = int(op)
        if verb == body.LIFT or (verb == body.DRAW and not top > frontier):
            event = self.ordinary(memory, h, stamps)
            if event.verb != verb:
                raise ArithmeticError("Event changed on recomputation")
            self.counts["lift" if verb == body.LIFT else "outside"] += 1
            return event
        self.counts["certified" if verb == body.DRAW else "control"] += 1
        ink = result[5:].astype("uint8").tobytes() if verb == body.DRAW else None
        return steps.Event(verb, float(value), ink, None, None, None, 0, None, 0)

    @torch.inference_mode()
    def decode(self, memory, stamps, *, prefix=None, maximum=192, width=4096):
        prior = 0 if prefix is None else prefix.event.size(1)
        if not 1 <= maximum <= len(self.state.places) - prior or not 1 <= width <= 4096:
            raise ValueError("Reply exceeds working space")
        if torch.is_autocast_enabled(self.dev.type):
            raise ValueError("Use ordinary float32 inference")
        first = None
        begin = steps.fresh(1, self.dev)
        if prefix is None:
            self.state.begin(memory)
            advance(self.canvas, begin)
        else:
            # The actual edited pictures prefill the history once. The next
            # state after that prefilling produces the very first new action.
            h, past = self.model.decode(memory, steps.append(begin, prefix), cache=True)
            self.state.begin(memory, past)
            first = self.ordinary(memory, h[:, -1:], stamps)
            self.counts["prefix"] += 1
        written = 0
        events = []
        reason = "limit"
        for i in range(maximum):
            event = first if i == 0 and first is not None else self.take(memory, stamps)
            written += event.size
            if written > width:
                reason = "width"
                break
            events.append(event)
            if event.verb == body.HALT:
                reason = "eos"
                break
        return steps.Emission(tuple(events), reason)


class Recorded(paper.Writer):
    """The page, stamp bank and reply layout belong to the original pen."""

    @torch.inference_mode()
    def __init__(self, writer, *, capture=True, sizes=(256, 1024, 4096), actions=256):
        super().__init__(writer.camera, writer.model, writer.spec)
        if not sizes or sorted(set(sizes)) != list(sizes) or any(not 0 < v <= 4096 for v in sizes):
            raise ValueError("Require strictly increasing capacities")
        self.lock = RLock()
        self.slots = {s: Slot(self.model, s, actions, capture=capture) for s in sizes}
        self.actions = actions

    def counts(self):
        return dict(sum((s.counts for s in self.slots.values()), Counter()))

    def state_bytes(self):
        return sum(x.nbytes for s in self.slots.values() for x in (*s.state.tensors(), *s.canvas))

    @torch.inference_mode()
    def write(self, page, *, prefix=(), maximum=192, width=4096, cache=True, full=False):
        if full or not cache:
            raise ValueError("Use the standard execution for a trace without caching")
        if len(prefix) + maximum > self.actions:
            raise ValueError("Request a larger history when recording the program")
        with self.lock:
            observed = paper.observe(self.camera, [page], self.device)
            source = observed[1].size(1)
            slot = next((v for k, v in self.slots.items() if k >= source), None)
            if slot is None:
                raise ValueError("Source outside the recorded buckets")
            prior = paper.feedback(self.camera, prefix, self.device)
            pixels, roles = observed
            if not torch.isfinite(pixels).all():
                raise ValueError("Nonfinite observations")
            stamps = (pixels[..., 128:].float() * 255).round()
            if not ((stamps >= 0) & (stamps <= 255)).all():
                raise ValueError("Invalid source tiles")
            memory = self.model.encode(pixels, roles)
            emission = slot.decode(memory, stamps.byte(), prefix=prior, maximum=maximum, width=width)
            return paper.Answer.render(page, emission)


def recorded(model, *, capture=True, sizes=(256, 1024, 4096), actions=256):
    """Return a view sharing all parameters. The ordinary model remains available."""
    from .tied_language import TiedWriting

    if not isinstance(model, TiedWriting):
        raise TypeError("Supply the trained Tied visual writer")
    core = Recorded(model.writer.writer, capture=capture, sizes=sizes, actions=actions)
    out = copy(model)
    out.writer = copy(model.writer)
    out.writer.writer = core
    if out.inventory() != model.inventory():
        raise ArithmeticError("Inventory changed during compilation")
    return out
