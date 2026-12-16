"""Choose a single visual answer, pooling the model's existing actions.

No spelling information is passed through this boundary. The caller asks
for a one-glyph answer. Ordinary unconstrained writing is a separate call.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from radial import glyph_law as paint
from radial import stream_visible_reply as net
from radial import stream_visible_steps as motion
from radial import stream_written_page as page
from .one_law import Bank, Decision, Route, decide, key


def draw_logits(head, vector):
    """Normalized log mass over the whole drawing bank in its original order."""
    if isinstance(head, paint.Dense):
        return head.rows(vector).float().double().log_softmax(-1)
    if not isinstance(head, paint.Shared):
        raise TypeError("Use a categorical pen")
    top = (head.root(vector).float() + head.bias).double().log_softmax(-1)
    groups = torch.arange(head.groups, device=vector.device)
    leaves = head.inside(head.project(vector)[:, None, :], groups)
    masses = leaves.double().log_softmax(-1) + top[:, paint.DIRECT :, None]
    return torch.cat([top[:, : paint.DIRECT], masses.flatten(1)[:, : head.total - paint.DIRECT]], dim=1)


def _verbs(model, memory, h):
    x = model.verbs(memory, h).float()[:, -1].clone()
    x[:, net.LIFT].masked_fill_(~memory.cells.any(1), -torch.inf)
    return x.double().log_softmax(-1)


def _one(model, memory, h, indices):
    """Conditional log mass of ending at the start, in chunks of possible starts."""
    s = memory.cells.shape[1]
    columns = torch.arange(s, device=h.device)
    terms = []
    for pos in indices.split(128):
        where = pos[None, :]
        logits = model.stops(memory, h.expand(1, len(pos), -1), where)
        legal = (columns >= pos[:, None]) & (columns <= memory.last[0, pos][:, None])
        end = logits[0].double().masked_fill(~legal, -torch.inf).log_softmax(-1)
        terms.append(end.gather(1, pos[:, None])[:, 0])
    return torch.cat(terms)


@dataclass(frozen=True)
class Evidence:
    """Absolute log masses for independent replay. None of these are target scores."""

    draw: np.ndarray
    start: np.ndarray
    single: np.ndarray
    control: np.ndarray
    stops: tuple[tuple[tuple[Route, float], ...], ...]


def _source(visible, roles, stamps):
    source = tuple((i, c) for i, c in enumerate(visible.positions) if isinstance(c, page.Glyph))
    positions = [i for i, c in source]
    if (
        roles[0, : len(visible.positions)].tolist() != list(visible.roles)
        or (roles[0, len(visible.positions) :] != net.SOURCE_PAD).any()
    ):
        raise ValueError("Input role vector does not describe the supplied page")
    prior = {}
    for (_, cell), raw in zip(source, stamps[0, positions].cpu().numpy(), strict=True):
        x = key(cell)
        data = raw.tobytes()
        if prior.setdefault(x, data) != data:
            raise ValueError("Cannot pool copies with different measured feedback")
    return source


class Single:
    """Local one-glyph interface for a frozen categorical visual writer.

    Single(pen) accepts an equisymbol.model.Model. The argument can also be
    the underlying radial.stream_written_page.Writer, for raw Page input.
    The first legal source position is zero-based in Page.positions, where
    roles also occupy positions. Every finished candidate carries an actual
    stop factor and the evidence is never reinterpreted as a free reply.
    """

    def __init__(self, pen):
        if isinstance(pen, page.Writer):
            self.pipeline = None
            self.writer = pen
        else:
            self.pipeline = pen
            self.writer = pen.writer.writer
        head = self.writer.model.paint
        if not isinstance(head, (paint.Shared, paint.Dense)):
            raise TypeError("Use a trained Dense or Shared visual writer")
        self.bank = Bank(head.bank.detach().cpu().numpy())
        self.device = head.bank.device

    def __call__(self, *parts, source=None, **options):
        if self.pipeline is None:
            raise TypeError("Use .page() when supplying a raw writer")
        q = self.pipeline.prepare(*parts).working.visual
        p = None if source is None else self.pipeline.prepare(source).working.visual
        return self.page(page.Page.query(q, passage=p), **options)

    @torch.inference_mode()
    def page(self, visible, **options):
        """Supply an already anonymous page. The camera sees its pixels."""
        observation = page.observe(self.writer.camera, [visible], self.device)
        return self.measured(visible, observation, **options)

    @torch.inference_mode()
    def measured(
        self, visible, observation, *, limit=64, block=8, audit=False
    ) -> Decision | tuple[Decision, Evidence]:
        """Use a trusted camera observation aligned with the original page.

        Neural forward evaluation uses the model's precision. Reductions for
        the probability law use float64. Matched visible copies share their
        conditional stop. An identical 16x16 drawing has a separate state.
        """
        model = self.writer.model
        if model.training or model.cfg.groups < 2:
            raise ValueError("Use evaluation weights with room for a mark and a stop")
        pixels, roles = observation
        if roles.ndim != 2 or len(roles) != 1 or pixels.shape != (*roles.shape, net.EYE):
            raise ValueError("Use the aligned camera output for a single page")
        if (
            len(visible.positions) > roles.shape[1]
            or pixels.device != self.device
            or roles.device != self.device
        ):
            raise ValueError("Camera size or device mismatch")
        raw = (pixels[..., 128:].float() * 255).round()
        if not ((raw >= 0) & (raw <= 255)).all():
            raise ValueError("Invalid camera plane")
        stamps = raw.byte()
        source = _source(visible, roles, stamps)
        mem = model.encode(pixels, roles)
        history = motion.fresh(1, self.device)
        h, _ = model.decode(mem, history)
        verbs = _verbs(model, mem, h)[0]
        controls = verbs[[net.HALT, net.FIND, net.BREAK]].cpu().numpy()
        drawings = draw_logits(model.paint, model.stroke(h[:, 0]))[0] + verbs[net.DRAW]
        draws = drawings.cpu().numpy()
        pos = torch.tensor([i for i, _ in source], device=self.device, dtype=torch.long)
        if len(source):
            start = model.starts(mem, h)[0, 0, pos].double().log_softmax(-1) + verbs[net.LIFT]
            single = start + _one(model, mem, h, pos)
            starts, singles = start.cpu().numpy(), single.cpu().numpy()
        else:
            starts = singles = np.empty(0, dtype=np.float64)

        trace = []

        def stop(paths):
            # Two routes can return the same visible image while depositing
            # different bytes in the canvas. Always read the actual action.
            changes = torch.stack(
                [stamps[0, r.index] if r.origin == "lift" else model.paint.bank[r.index] for r in paths]
            )
            n = len(paths)
            device = self.device
            duplicate = torch.zeros(n, dtype=torch.long, device=device)
            copies = motion.take(mem, duplicate)
            seen = net.Canvas(
                changes[:, None, None, :].expand(-1, 1, 3, -1).float() / 255.0,
                torch.full((n, 1), net.INK, dtype=torch.long, device=device),
                torch.ones((n, 1), dtype=torch.long, device=device),
            )
            output, _ = model.decode(copies, motion.append(motion.fresh(n, device), seen))
            values = _verbs(model, copies, output)[:, net.HALT].tolist()
            if audit:
                trace.append(tuple(zip(paths, values, strict=True)))
            return values

        decision = decide(
            self.bank, source, draws, starts, singles, controls, stop, limit=limit, block=block
        )
        if not audit:
            return decision
        return decision, Evidence(draws, starts, singles, controls, tuple(trace))
