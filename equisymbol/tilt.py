"""Optional order-sensitive feedback for a run of quoted glyphs.

Each stamp has 256 bytes. Retain both endpoints and tilt only the weights
inside the mean from three quarters to five quarters. No spelling, source
address or trainable parameter enters the recurrent state. An edit to a
glyph can still be invisible when its 16 by 16 camera view does not change.
"""

from __future__ import annotations

from copy import copy
from dataclasses import replace

import torch
from torch.nn import functional as F
from radial import (
    stream_written_page as page,
    stream_visible_reply as net,
    stream_visible_steps as steps,
)


def _images(x):
    if (
        not isinstance(x, torch.Tensor)
        or x.dtype != torch.uint8
        or x.ndim != 3
        or x.shape[-1] != net.AREA
        or not 1 <= x.shape[1] <= 4096
        or not 1 <= x.shape[0]
        or x.shape[0] * x.shape[1] > 131072
    ):
        raise ValueError("Use nonempty B by S rows of byte stamps, at most 4096 cells per row")


def _mean(total, extra, width):
    # Long spans use a single quotient. The largest integer fits in 35 bits.
    d = 4 * (width - 3).clamp_min(1)
    tilted = ((total * d + extra).double() / (d * width * 255)).float()
    # Preserve the original operation order exactly for the short case.
    old = (total.float() / width) / 255
    return torch.where(width >= 4, tilted, old)


def strip(stamps):
    """Three planes for one unlabelled strip. Shape N by 256 to 3 by 256."""
    if not isinstance(stamps, torch.Tensor) or stamps.ndim != 2:
        raise ValueError("Supply one strip")
    _images(stamps[None])
    n = len(stamps)
    ends = stamps[[0, -1]].float() / 255
    width = stamps.new_tensor(n, dtype=torch.long)
    interior = stamps[1:-1]
    j = torch.arange(len(interior), device=stamps.device, dtype=torch.long)
    extra = ((2 * j + 3 - n)[:, None] * interior).sum(0)
    middle = _mean(stamps.sum(0, dtype=torch.long), extra, width)
    return torch.stack((ends[0], middle, ends[1]))


class Intervals:
    """Two integer prefix sums suffice for any inclusive interval.

    The absolute positions are for addressing these sums. Only relative
    positions contribute to the final picture.
    """

    def __init__(self, stamps):
        _images(stamps)

        def partial(x):
            return F.pad(x.cumsum(dim=1, dtype=torch.long), (0, 0, 1, 0))

        i = torch.arange(stamps.size(1), device=stamps.device, dtype=torch.long)
        self.count = stamps.size(1)
        self.total = partial(stamps)
        self.first = partial(stamps * i[None, :, None])

    def _view(self, u, v):
        # The absolute first moment converts to a centred moment by
        # subtracting the midpoint times the total over the interior.
        def at(t):
            return net.gather(self.total, t)

        left, right = at(u), at(v + 1)
        inside_start, inside_end = at(u + 1), at(v)
        moment = net.gather(self.first, v) - net.gather(self.first, u + 1)
        change = 2 * moment - (u + v)[..., None] * (inside_end - inside_start)
        middle = _mean(right - left, change, (v - u + 1)[..., None])
        return torch.stack(
            ((inside_start - left).float() / 255, middle, (right - inside_end).float() / 255), 2
        )

    def view(self, start, stop):
        """Query equally shaped B by T integral start and end arrays."""
        for x in (start, stop):
            if (
                not isinstance(x, torch.Tensor)
                or x.dtype not in (torch.int32, torch.int64)
                or x.device != self.total.device
                or x.ndim != 2
                or x.size(0) != len(self.total)
                or not 0 < x.numel() <= 131072
            ):
                raise ValueError("Use matched integer interval rows on the same device")
        if start.shape != stop.shape or not ((start >= 0) & (start <= stop) & (stop < self.count)).all():
            raise ValueError("Interval outside source row")
        return self._view(start.long(), stop.long())

    def commit(self, turn):
        """Convert a decoder turn to visible feedback, with zero-width controls."""
        action = turn.verb[:, None]
        lift = action == net.LIFT
        zero = ~lift & (action != net.DRAW)
        u = turn.pointer.first[:, None].masked_fill(~lift, 0)
        v = turn.pointer.last[:, None].masked_fill(~lift, 0)
        copied = self._view(u, v)
        drawn = turn.stamp[:, None, None, :].float() / 255
        ink = torch.where(lift[..., None, None], copied, drawn).masked_fill(zero[..., None, None], 0)
        return net.Canvas(
            ink, action.masked_fill(~zero, net.INK), torch.where(lift, v - u + 1, (~zero).long())
        )


def feedback(camera, sequence, device):
    """Restore a visible history. Drawn stamps are already in model coordinates."""
    if not sequence:
        return None
    if len(sequence) >= 2048:
        raise ValueError("Leave room for at least one new event")
    frames = []
    positions = 0
    for event in sequence:
        if isinstance(event, page.Fragment):
            n = len(event.cells)
            positions += n
            if positions > 4096:
                raise ValueError("Prefix exceeds 4096 cells")
            frames.append((strip(event.tensor(camera).to(device)), net.INK, n))
        elif event in (page.FIND, page.FIELD):
            frames.append(
                (
                    torch.zeros((3, net.AREA), device=device),
                    net.LOOKUP if event == page.FIND else net.FIELD,
                    0,
                )
            )
        else:
            raise ValueError("Missing event or unknown control")
    marks, flags, widths = zip(*frames)
    return net.Canvas(
        torch.stack(marks)[None],
        torch.tensor([flags], device=device),
        torch.tensor([widths], device=device),
    )


@torch.inference_mode()
def _decode(model, view, *, prefix, maximum=128, width=4096, cache=True, full=False):
    for n, k in ((maximum, model.cfg.groups), (width, 4096)):
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= k:
            raise ValueError("Outside writer limits")
    if model.training or not isinstance(cache, bool) or not isinstance(full, bool):
        raise ValueError("Require inference weights and boolean options")
    pixels, roles = view
    if not torch.isfinite(pixels).all():
        raise ValueError("Invalid observed features")
    b, device = len(roles), roles.device
    history = steps.fresh(b, device)
    if prefix is not None:
        if b != 1 or maximum + prefix.event.size(1) > model.cfg.groups:
            raise ValueError("Shorten the history and continuation")
        history = steps.append(history, prefix)
    byte = (pixels[..., 128:].float() * 255).round()
    if not ((byte >= 0) & (byte <= 255)).all():
        raise ValueError("Invalid raster values")
    book = Intervals(byte.byte())
    memory = model.encode(*view)
    live = torch.ones(b, device=device, dtype=torch.bool)
    count = torch.zeros(b, device=device, dtype=torch.long)
    steps_taken = []
    past = None
    for k in range(maximum):
        h, past = model.decode(memory, history, past=past if cache else None, cache=cache)
        decision = steps.decide(model, memory, h[:, -1:], live, full=full)
        steps_taken.append(decision)
        if k + 1 == maximum:
            break
        entry = book.commit(decision)
        count += entry.width[:, 0]
        live = live & (decision.verb != net.HALT) & (count <= width)
        if not live.any():
            break
        history = entry if cache else steps.append(history, entry)
    return steps.collect(steps_taken, width)


class _Ordered(page.Writer):
    @torch.inference_mode()
    def write(self, source, *, prefix=(), **options):
        view = page.observe(self.camera, [source], self.device)
        prior = feedback(self.camera, prefix, self.device)
        (run,) = _decode(self.model, view, prefix=prior, **options)
        return page.Answer.render(source, run)

    @torch.inference_mode()
    def write_batch(self, pages, **options):
        view = page.observe(self.camera, pages, self.device)
        runs = _decode(self.model, view, prefix=None, **options)
        return [page.Answer.render(s, r) for s, r in zip(pages, runs, strict=True)]


def tilt(pipeline):
    """Fork a greedy Continuation with ordered feedback and shared weights.

    Use tilt(pipe).write(question, source, history=prior). All replies still
    contain the exact original pixels of lifted cells. Greedy choices and
    later stopping times may change after a long lift. Past scores do not
    transfer to the new writer.
    """
    from .continuation import Continuation

    if (
        not isinstance(pipeline, Continuation)
        or type(getattr(pipeline.writer, "writer", None)) is not page.Writer
    ):
        raise TypeError("Use a greedy visual writer from equisymbol.writer.load")

    class OrderedContinuation(Continuation):
        def write(self, *args, **kwargs):
            result = super().write(*args, **kwargs)
            reply = result.reply
            return replace(
                result, reply=replace(reply, trace=dict(reply.trace, strip_average="tilted-quarter"))
            )

    pen = copy(pipeline.writer)
    current = pen.writer
    pen.writer = _Ordered(current.camera, current.model, current.spec)
    return OrderedContinuation(pen, device=pipeline.device, layer=pipeline.layer, pages=pipeline.pages)
