"""Optional position-sensitive feedback, with unchanged source and output bytes."""

from __future__ import annotations

import torch
from torch.nn import functional as F
from . import stream_visible_reply as net, stream_visible_steps as step, stream_written_page as ink


def check(slope):
    if not isinstance(slope, int) or isinstance(slope, bool) or slope not in (-1, 0, 1):
        raise ValueError("Choose one of the three declared slopes")


def mix(mass, moment, n, slope):
    """Totals are unscaled bytes. Reproduce the original two roundings at zero."""
    basic = mass.float() / n.float() / 255
    if not slope:
        return basic
    candidate = ((4 * n * mass + slope * moment) / (1020 * n.square())).float()
    return torch.where(n >= 4, candidate, basic)


class Prefix:
    """One preparation per source. Exact real integer totals fit under 2**53."""

    def __init__(self, stamps, slope):
        check(slope)
        if (
            stamps.ndim != 3
            or stamps.shape[-1] != net.AREA
            or stamps.dtype != torch.uint8
            or not 1 <= stamps.shape[1] <= 4096
            or not stamps.shape[0]
        ):
            raise ValueError("Supply complete byte stamp rows")
        self.stamps = stamps
        self.slope = slope
        ordinal = torch.arange(stamps.shape[1], dtype=torch.float64, device=stamps.device)

        def prefix(x):
            return F.pad(x.cumsum(1, dtype=torch.float64), (0, 0, 1, 0))

        self.mass = prefix(stamps)
        self.raw = prefix(stamps * (2 * ordinal[:, None])) if slope else None

    def summary(self, start, end):
        """Inclusive intervals from a certified source selector."""
        if (
            start.shape != end.shape
            or start.ndim != 2
            or len(start) != len(self.stamps)
            or any(
                x.dtype not in (torch.int32, torch.int64) or x.device != self.stamps.device
                for x in (start, end)
            )
        ):
            raise ValueError("Supply one address per endpoint")
        torch._assert_async(
            ((start >= 0) & (start <= end) & (end < self.stamps.size(1))).all(), "Invalid interval"
        )

        def difference(x):
            return net.gather(x, end + 1) - net.gather(x, start)

        s = difference(self.mass)
        m = None if self.raw is None else difference(self.raw) - (start + end)[..., None] * s
        n = (end - start + 1).double()[..., None]
        return torch.stack(
            (
                net.gather(self.stamps, start).float() / 255,
                mix(s, m, n, self.slope),
                net.gather(self.stamps, end).float() / 255,
            ),
            2,
        )

    def feed(self, turn):
        """The drawing's address or selection score is never part of the input."""
        act = turn.verb[:, None]
        a = turn.pointer.first[:, None]
        b = turn.pointer.last[:, None]
        lift = act == net.LIFT
        drawing = act == net.DRAW
        cells = lift | drawing
        piece = self.summary(a.masked_fill(~lift, 0), b.masked_fill(~lift, 0))
        single = turn.stamp[:, None, None, :].float() / 255
        picture = torch.where(lift[..., None, None], piece, single).masked_fill(
            ~cells[..., None, None], 0.0
        )
        width = torch.where(lift, b - a + 1, drawing.long())
        return net.Canvas(picture, act.masked_fill(cells, net.INK), width)


def single(raw, slope):
    """Re-enter from an anonymous strip alone, without the prefix-sum table."""
    check(slope)
    if (
        raw.ndim != 2
        or raw.shape[1] != net.AREA
        or raw.dtype != torch.uint8
        or not 1 <= len(raw) <= 4096
    ):
        raise ValueError("Expected one to 4096 byte stamps")
    n = len(raw)
    w = 2 * torch.arange(n, dtype=torch.float64, device=raw.device) + 1 - n
    s = raw.sum(0, dtype=torch.float64)
    mid = mix(s, (w[:, None] * raw).sum(0), s.new_tensor(n), slope)
    return torch.stack((raw[0].float() / 255, mid, raw[-1].float() / 255))


def feedback(eye, sequence, device, slope):
    check(slope)
    prefix = ink.feedback(eye, sequence, device)
    if not slope or prefix is None:
        return prefix
    for j, part in enumerate(sequence):
        if isinstance(part, ink.Fragment) and len(part.cells) >= 4:
            prefix.ink[0, j] = single(part.tensor(eye), slope)
    return prefix


@torch.inference_mode()
def decode(writer, pixels, roles, *, slope, maximum=128, width=4096, prefix=None):
    check(slope)
    if (
        writer.training
        or not 1 <= maximum <= writer.cfg.groups
        or not 1 <= width <= 4096
        or pixels.shape != (*roles.shape, net.EYE)
        or roles.ndim != 2
        or not torch.isfinite(pixels).all()
        or not ((roles >= 0) & (roles <= net.SOURCE_PAD)).all()
        or not (roles != net.SOURCE_PAD).any(1).all()
    ):
        raise ValueError("Expected a complete page and an evaluation model")
    quantized = (pixels[..., 128:].float() * 255).round()
    if not ((quantized >= 0) & (quantized <= 255)).all():
        raise ValueError("Ink out of range")
    sensor = Prefix(quantized.byte(), slope)
    mem = writer.encode(pixels, roles)
    history = step.fresh(len(roles), pixels.device)
    if prefix is not None:
        if len(roles) != 1 or prefix.event.size(1) + maximum > writer.cfg.groups:
            raise ValueError("Resume one bounded prefix")
        history = step.append(history, prefix)
    active = torch.ones(len(roles), dtype=torch.bool, device=pixels.device)
    count = torch.zeros_like(active, dtype=torch.long)
    past = None
    actions = []
    for j in range(maximum):
        h, past = writer.decode(mem, history, past=past, cache=True)
        turn = step.decide(writer, mem, h[:, -1:], active)
        actions.append(turn)
        if j + 1 == maximum:
            break
        history = sensor.feed(turn)
        count += history.width[:, 0]
        active = active & (turn.verb != net.HALT) & (count <= width)
        if not active.any():
            break
    return step.collect(actions, width)


@torch.inference_mode()
def write(writer, page, *, slope, prefix=(), **limits):
    batch = ink.observe(writer.camera, [page], writer.device)
    prior = feedback(writer.camera, prefix, writer.device, slope)
    (event,) = decode(writer.model, *batch, slope=slope, prefix=prior, **limits)
    return ink.Answer.render(page, event)
