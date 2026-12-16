"""Single-reader inference, with four tentative marks per host inspection.

A graph only sees static buffers. The camera and the complete copy and
drawing solvers run outside it. Unresolved actions invalidate the rest
of the speculative block. The ordinary decoder remains available.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from threading import Lock

import torch
from torch.nn import functional as F

from radial import glyph_law as law, stream_written_page as page
from radial import stream_visible_reply as net, stream_visible_steps as steps


def _proposal(head, mark):
    """A valid in-bank address, and whether it beats every excluded group.

    Within and across retained groups, break all ties by physical address.
    topk need not break ties stably. An omitted group that could matter,
    including a tie at the cutoff, forces a full search.
    """
    root = head.root(mark).float() + head.bias
    direct, idx = root[:, : law.DIRECT].max(-1, keepdim=True)
    group, where = root[:, law.DIRECT :].topk(min(head.groups, 5))
    chosen = where[:, :4]
    leaves = head.inside(head.project(mark)[:, None, :], chosen).log_softmax(-1)
    term, place = leaves.max(-1)
    scores = torch.cat((direct, group[:, :4] + term), -1)
    addresses = torch.cat((idx, law.DIRECT + chosen * law.FAN + place), -1)
    best = scores.amax(-1, keepdim=True)
    # Avoid an illegal pointer even if a speculative path is nonfinite.
    answer = torch.where(scores == best, addresses, head.total).amin(-1)
    certain = best[:, 0].isfinite() & (answer < head.total)
    if head.groups > 4:
        certain = certain & (best[:, 0] > group[:, 4])
    return answer.clamp_max(head.total - 1), certain


@dataclass(frozen=True)
class Counts:
    calls: int
    tentative: int
    examined: int
    copies: int
    drawings_repaired: int


def _sized(n, maximum):
    return isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= maximum


def _canvas(out, source):
    for dest, orig in zip(out, source, strict=True):
        dest.copy_(orig)


class Replay:
    """One frozen FP32 Shared writer, one request at a time on its original stream.

    Hold the writer and its buffers fixed for this object's lifetime. Eager
    execution with graph=False makes every transition testable on CPU.
    """

    @torch.inference_mode()
    def __init__(self, writer, source_capacity, decisions, *, graph=True):
        if not isinstance(writer, net.Writer) or not isinstance(writer.paint, law.Shared):
            raise TypeError("This decoder needs a hierarchical visual writer")
        cfg = writer.cfg
        if not _sized(source_capacity, 4096) or source_capacity % 4 or not _sized(decisions, cfg.groups):
            raise ValueError("Need a four-aligned source bound and a positive output bound")
        self.writer = writer
        # Keep allocations reachable. Replacing a module after capture would
        # otherwise leave the graph reading memory it no longer owns.
        self._frozen = tuple(writer.parameters()) + tuple(writer.buffers())
        self._storage = tuple(x.data_ptr() for x in self._frozen)
        self.source_capacity = source_capacity
        self.decisions = decisions
        self.lock = Lock()
        self.device = device = next(writer.parameters()).device
        if graph and device.type != "cuda":
            raise ValueError("CUDA required for graph replay")
        self.stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        if any(
            v.device != device or (v.is_floating_point() and v.dtype != torch.float32)
            for v in (*writer.parameters(), *writer.buffers())
        ):
            raise ValueError("Use a single device with FP32 weights")
        self._check()
        if writer.paint.total >= 1 << 24:
            raise ValueError("Addresses must be exactly representable")
        self.bank = writer.paint.bank.cpu().contiguous().numpy().tobytes()
        self.frame = steps.fresh(1, device)
        self.zero = steps.fresh(1, device)
        self.active = torch.ones(1, dtype=torch.bool, device=device)
        self.position = torch.zeros(1, dtype=torch.long, device=device)
        self.axis = torch.arange(decisions, device=device)
        self.logs = torch.empty((decisions, 3), device=device)
        self.states = torch.empty((decisions, 1, cfg.width), device=device)
        self.valid = torch.ones((1, 1, 1, source_capacity), dtype=torch.bool, device=device)
        self.cells = torch.ones(1, dtype=torch.bool, device=device)

        def pair(cap):
            return tuple(
                torch.zeros((1, cfg.heads, cap, cfg.width // cfg.heads), device=device) for _ in range(2)
            )

        self.cache = [pair(decisions) for _ in writer.layers]
        self.cross = pair(source_capacity)
        self.graph = None
        if graph:
            with torch.cuda.device(device):
                side = torch.cuda.Stream(device=device)
                side.wait_stream(self.stream)
                with torch.cuda.stream(side):
                    for _ in range(3):
                        self.position.zero_()
                        self._step()
                    self.position.zero_()
                side.synchronize()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=side):
                    self._step()
                self.stream.wait_stream(side)

    def _check(self):
        if self.stream is not None:
            current = (*self.writer.parameters(), *self.writer.buffers())
            if len(current) != len(self._storage) or any(
                x is not orig or x.data_ptr() != ptr
                for x, orig, ptr in zip(current, self._frozen, self._storage, strict=True)
            ):
                raise RuntimeError("The captured model storage has changed")
        if self.writer.training or torch.is_autocast_enabled(self.device.type):
            raise ValueError("Use an FP32 evaluation writer outside autocast")
        if self.stream is not None:
            if torch.cuda.current_stream(self.device) != self.stream:
                raise ValueError("Decode on the stream used for capture")
            if torch.backends.cuda.matmul.allow_tf32:
                raise ValueError("Disable TF32 during capture and decoding")

    def _step(self):
        # Same transformations as Layer.forward. Append in place, masking
        # the tail including any abandoned work from a previous block.
        model = self.writer
        x = model.feedback(self.frame)
        angle = model.angle.index_select(2, self.position)
        valid = (self.axis <= self.position)[None, None, None, :]
        for layer, (keys, values) in zip(model.layers, self.cache, strict=True):
            q, k, v = layer.qkv(layer.norm(x)).view(1, 1, 3, layer.heads, -1).unbind(2)
            keys.index_copy_(2, self.position, net.rotate(k, angle).transpose(1, 2))
            values.index_copy_(2, self.position, v.transpose(1, 2))
            y = F.scaled_dot_product_attention(
                net.rotate(q, angle).transpose(1, 2), keys, values, attn_mask=valid
            )
            x = x + layer.mix(y.reshape_as(x))
            if layer.with_page:
                z = layer.query(layer.listen(x)).view(1, layer.heads, 1, -1)
                u = F.scaled_dot_product_attention(z, *self.cross, attn_mask=self.valid)
                x = x + layer.combine(u.reshape_as(x))
            g, u = layer.gate(layer.norm2(x)).chunk(2, -1)
            x = x + layer.finish(F.silu(g) * u)

        hidden = model.norm(x)
        self.states.index_copy_(0, self.position, hidden)
        logits = model.choose(hidden)[:, 0].float()
        logits[:, net.LIFT].masked_fill_(~self.cells, -torch.inf)
        logp, op = logits.log_softmax(-1).max(-1)
        address, certified = _proposal(model.paint, model.stroke(hidden)[:, 0])
        info = torch.stack((op.float(), logp, torch.where(certified, address, -1).float()), -1)
        self.logs.index_copy_(0, self.position, info)

        # Lifts use a placeholder here. Never expose the resulting
        # continuation, even if the eventual lifted picture is blank.
        draw = op == net.DRAW
        stamp = model.paint.bank.index_select(0, address).float() / 255
        self.frame.ink.copy_(stamp.masked_fill(~draw[:, None], 0)[:, None, None, :])
        self.frame.event.copy_(op[:, None])
        self.frame.width.copy_(draw[:, None])
        self.position.add_(1)

    def _load(self, pixels, roles, prefix, maximum):
        n = roles.size(1)
        if not 1 <= n <= self.source_capacity or pixels.shape != (1, n, net.EYE) or roles.size(0) != 1:
            raise ValueError("Use one complete source within the reserved space")
        stamps = (pixels[..., 128:].float() * 255).round()
        if (
            roles.device != self.device
            or pixels.device != self.device
            or pixels.dtype != torch.float32
            or not (
                torch.isfinite(pixels).all()
                & ((roles >= 0) & (roles <= net.SOURCE_PAD)).all()
                & (roles != net.SOURCE_PAD).any()
                & ((stamps >= 0) & (stamps <= 255)).all()
            )
        ):
            raise ValueError("Bad source measurements or roles")
        memory = self.writer.encode(pixels, roles)
        for dest, tensor in zip(self.cross, (memory.key, memory.value), strict=True):
            dest[:, :, :n].copy_(tensor)
            dest[:, :, n:].zero_()
        self.valid[:, :, :, :n].copy_(memory.valid)
        self.valid[:, :, :, n:].zero_()
        self.cells.copy_(memory.cells.any(1))
        # A speculative branch might end up nonfinite. Clear the full
        # cache between requests instead of relying on masks over NaNs.
        for k, v in self.cache:
            k.zero_()
            v.zero_()
        used = 0
        if prefix is not None:
            if (
                prefix.event.ndim != 2
                or prefix.ink.dtype != torch.float32
                or prefix.width.dtype != torch.long
                or prefix.event.dtype != torch.long
                or prefix.event.size(0) != 1
                or prefix.ink.shape != (*prefix.event.shape, 3, net.AREA)
                or prefix.width.shape != prefix.event.shape
                or any(x.device != self.device for x in prefix)
                or prefix.event.size(1) + maximum > self.decisions
                or not (
                    (
                        (prefix.event == net.INK)
                        | (prefix.event == net.LOOKUP)
                        | (prefix.event == net.FIELD)
                    ).all()
                    & ((prefix.ink >= 0) & (prefix.ink <= 1)).all()
                    & torch.where(
                        prefix.event == net.INK,
                        (prefix.width > 0) & (prefix.width <= 4096),
                        prefix.width == 0,
                    ).all()
                )
            ):
                raise ValueError("Invalid or overlong visual prefix")
            used = prefix.event.size(1)
        if used:
            # Left-shift the visible prefix. At step L the last committed
            # picture still needs to be read. Do not predict it again.
            _, prior = self.writer.decode(memory, prefix.shift(), cache=True)
            for target, layer in zip(self.cache, prior, strict=True):
                for buf, src in zip(target, layer, strict=True):
                    buf[:, :, :used].copy_(src)
            _canvas(self.frame, prefix.at(used - 1))
        else:
            _canvas(self.frame, self.zero)
        self.position.fill_(used)
        return used, memory, stamps.byte()

    @torch.inference_mode()
    def run(self, pixels, roles, *, maximum=128, width=4096, prefix=None, cache=True, full=False):
        """Return the additional emission and work counts, excluding any prefix."""
        if not cache or not _sized(maximum, self.decisions) or not _sized(width, 4096):
            raise ValueError("Use caching and bounded output lengths")
        if roles.ndim != 2:
            raise ValueError("Expected a row of visual roles")
        with self.lock:
            self._check()
            cursor, memory, stamps = self._load(pixels, roles, prefix, maximum)
            calls = tentative = copies = repaired = examined = count = 0
            events = []
            stop = "limit"
            while examined < maximum:
                number = min(4, maximum - examined)
                for _ in range(number):
                    if self.graph is None:
                        self._step()
                    else:
                        self.graph.replay()
                records = self.logs[cursor : cursor + number].cpu().tolist()
                calls += 1
                tentative += number
                end = cursor + number
                for op, p, item in records:
                    op = int(op)
                    item = int(item)
                    restore = op == net.LIFT or (op == net.DRAW and item < 0)
                    if restore:
                        turn = steps.decide(
                            self.writer, memory, self.states[cursor : cursor + 1], self.active, full=full
                        )
                        event = steps.collect([turn], 4096)[0].events[0]
                        if event.verb != op:
                            raise ArithmeticError("Action changed on replay")
                        copies += int(op == net.LIFT)
                        repaired += int(op == net.DRAW)
                        _canvas(self.frame, steps.feed(stamps, turn))
                        self.position.fill_(cursor + 1)
                        # No state from a rejected continuation may leak into
                        # the next accepted step, even if its scores overflowed.
                        if cursor + 1 < end:
                            for k, v in self.cache:
                                k[:, :, cursor + 1 : end].zero_()
                                v[:, :, cursor + 1 : end].zero_()
                    else:
                        raw = None
                        if op == net.DRAW:
                            raw = self.bank[item * net.AREA : (item + 1) * net.AREA]
                        event = steps.Event(op, p, raw, None, None, None, 0, None, 0)
                    examined += 1
                    cursor += 1
                    if count + event.size > width:
                        stop = "width"
                        break
                    events.append(event)
                    count += event.size
                    if op == net.HALT:
                        stop = "eos"
                        break
                    if restore:
                        break
                if stop != "limit":
                    break
            return steps.Emission(tuple(events), stop), Counts(
                calls, tentative, examined, copies, repaired
            )


class RapidWriter(page.Writer):
    """Drop-in single-request writer, keeping ordinary batch inference."""

    def __init__(self, original, source_capacity, decisions=192, *, graph=True):
        super().__init__(original.camera, original.model, original.spec)
        self.replay = Replay(self.model, source_capacity, decisions, graph=graph)

    @torch.inference_mode()
    def measured(self, source, *, prefix=(), **options):
        seen = page.observe(self.camera, [source], self.device)
        initial = page.feedback(self.camera, prefix, self.device)
        result, counts = self.replay.run(*seen, prefix=initial, **options)
        return page.Answer.render(source, result), counts

    def write(self, page, **options):
        return self.measured(page, **options)[0]


def accelerate(pipeline, source_capacity=1024, decisions=192):
    """Create a bounded single-user CUDA view of a Shared ink pipeline.

    Source capacity counts all observed positions including separators.
    Decisions include the visible prefix. Keep the underlying model fixed.
    """
    from .continuation import Continuation

    if not isinstance(pipeline, Continuation):
        raise TypeError("Expected a pipeline from equisymbol.writer.load")
    pen = copy(pipeline.writer)
    pen.writer = RapidWriter(pen.writer, source_capacity, decisions)
    return Continuation(pen, device=pipeline.device, layer=pipeline.layer, pages=pipeline.pages)
