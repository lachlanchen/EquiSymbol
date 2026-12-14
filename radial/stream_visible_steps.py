"""Greedy visual decoding. The causal decoder never needs the optional reading."""

from __future__ import annotations
from dataclasses import dataclass
from typing import NamedTuple
import math

import torch
from torch.nn import functional as F

from . import stream_visible_reply as net


class Address(NamedTuple):
    first: torch.Tensor
    last: torch.Tensor
    log_probability: torch.Tensor
    inspected: torch.Tensor
    frontier: torch.Tensor
    ties: torch.Tensor


def choose(first_logits, ends, cells, last, *, block=4, full=False):
    """Maximize p(first) p(last | first), preserving equal maxima.

    'ends' computes the stop logits for a B x K tensor of start positions.
    Each row denotes at least one available address. Earlier coordinates
    resolve ties. The bound covers the actual scores on this device.
    """
    if (
        first_logits.ndim != 2
        or first_logits.shape != cells.shape
        or last.shape != cells.shape
        or not first_logits.size(1)
        or not 1 <= block <= 4096
        or cells.dtype != torch.bool
    ):
        raise ValueError("Invalid start support")
    b, s = cells.shape
    if not 0 < s <= 4096 or b <= 0:
        raise ValueError("Unsupported page")
    if not cells.any(1).all():
        raise ValueError("No available interval")
    device = first_logits.device
    first = F.log_softmax(first_logits.double().masked_fill(~cells, -torch.inf), dim=1)
    sorted_logits, rank = first.sort(1, descending=True)
    pos = torch.arange(s, device=device)
    best = first.new_full((b,), -torch.inf)
    key = rank.new_full((b,), s * s)
    ties = torch.zeros_like(key)
    left = 0
    # A device reduction selects the best evaluated address under the full
    # tie key, independently of the order of equal start scores.
    while left < s:
        right = min(s, left + block)
        j = rank[:, left:right]
        active = cells.gather(1, j)
        length = last.gather(1, j)
        allowed = (pos >= j[..., None]) & (pos <= length[..., None])
        # A masked start is never selectable. Give its unused conditional
        # distribution a single valid element to avoid all-infinite reductions.
        allowed = torch.where(active[..., None], allowed, pos == 0)
        end_logits = ends(j)
        if end_logits.shape != (b, right - left, s):
            raise ValueError("Incomplete conditional scores")
        end_logits = end_logits.masked_fill(~active[..., None], 0.0)
        log_q = F.log_softmax(end_logits.double().masked_fill(~allowed, -torch.inf), dim=-1)
        v, e = log_q.max(2)
        joint = sorted_logits[:, left:right] + v
        local = joint.max(1).values
        pair = (j * s + e).masked_fill(joint != local[:, None], s * s).amin(1)
        equal = (log_q == v[:, :, None]).sum(2)
        many = (equal * (joint == local[:, None]) * active).sum(1)
        ties = torch.where(local > best, many, torch.where(local == best, ties + many, ties))
        key = torch.where(local > best, pair, torch.where(local == best, torch.minimum(key, pair), key))
        best = torch.maximum(local, best)
        left = right
        frontier = sorted_logits[:, left] if left < s else torch.full_like(best, -torch.inf)
        if full:
            if left == s:
                break
        elif (frontier < best).all():
            break
        # Bound dot-product workspace. All finite candidates still qualify.
        block = max(1, min(block * 4, 128, 2**20 // (s * b)))
    if not (torch.isfinite(best) & (frontier < best) & (key < s * s) & (ties > 0)).all():
        raise ArithmeticError("Uncertified or nonfinite lift")
    counts = cells.sum(1).clamp_max(left)
    return Address(key // s, key % s, best, counts, frontier, ties)


def address(writer, memory, h, *, full=False):
    if h.ndim != 3 or h.size(1) != 1:
        raise ValueError("Need one decision per row")
    begin = writer.starts(memory, h)[:, 0]

    def ends(ids):
        return writer.stops(memory, h.expand(-1, ids.shape[1], -1), ids)

    return choose(begin, ends, memory.cells, memory.last, full=full)


def take(memory, rows):
    return net.Memory(*(x.index_select(0, rows) for x in memory))


class Turn(NamedTuple):
    verb: torch.Tensor
    logp: torch.Tensor
    stamp: torch.Tensor
    pointer: Address


def decide(writer, memory, h, active, *, full=False):
    """Decide the event before scoring its conditional position."""
    if h.shape[:2] != (len(active), 1):
        raise ValueError("Bad hidden state shape")
    scores = writer.verbs(memory, h)[:, 0].float()
    scores[:, net.LIFT] = scores[:, net.LIFT].masked_fill(~memory.cells.any(1), -torch.inf)
    value, verb = torch.log_softmax(scores, dim=-1).max(1)
    verb = verb.masked_fill(~active, net.IGNORE)
    stamp = writer.paint(writer.stroke(h))[:, 0].float()
    torch._assert_async(
        (torch.isfinite(value) & torch.isfinite(stamp).all(1)).all(), "Nonfinite prediction"
    )
    raw = (stamp * 255).round().byte().masked_fill((verb != net.DRAW)[:, None], 0)
    at = torch.nonzero(verb == net.LIFT).flatten()
    pointer = Address(
        *(
            torch.zeros_like(verb, dtype=dt)
            for dt in (torch.long, torch.long, torch.double, torch.long, torch.double, torch.long)
        )
    )
    if len(at):
        picks = address(writer, take(memory, at), h.index_select(0, at), full=full)
        for dest, selected in zip(pointer, picks, strict=True):
            dest.index_copy_(0, at, selected)
    return Turn(verb, value, raw, pointer)


def fresh(size, device):
    return net.Canvas(
        torch.zeros((size, 1, 3, net.AREA), device=device),
        torch.full((size, 1), net.BEGIN, dtype=torch.long, device=device),
        torch.zeros((size, 1), dtype=torch.long, device=device),
    )


def feed(stamps, turn):
    return net.display(
        stamps,
        turn.stamp[:, None, :],
        turn.verb[:, None],
        turn.pointer.first[:, None],
        turn.pointer.last[:, None],
    )


def append(left, right):
    return net.Canvas(*(torch.cat([a, b], dim=1) for a, b in zip(left, right, strict=True)))


@dataclass(frozen=True)
class Event:
    verb: int
    logp: float
    ink: bytes | None
    begin: int | None
    end: int | None
    address: float | None
    inspected: int
    next_bound: float | None
    ties: int

    @property
    def size(self):
        if self.verb == net.LIFT:
            return self.end - self.begin + 1
        return int(self.verb == net.DRAW)

    def __post_init__(self):
        if self.verb not in range(net.IGNORE) or not math.isfinite(self.logp) or self.logp > 0:
            raise ValueError("Unknown decision")
        if self.verb == net.DRAW:
            if not isinstance(self.ink, bytes) or len(self.ink) != net.AREA:
                raise ValueError("Use one byte stamp")
        elif self.ink is not None:
            raise ValueError("Only a drawing supplies pixels")
        if self.verb == net.LIFT:
            if (
                self.begin is None
                or self.end is None
                or not 0 <= self.begin <= self.end < 4096
                or self.address is None
                or not math.isfinite(self.address)
                or self.address > 0
                or self.ties < 1
                or self.inspected < 1
                or (self.next_bound is not None and not self.next_bound < self.address)
            ):
                raise ValueError("Incomplete lift certificate")
        elif (
            any(k is not None for k in (self.begin, self.end, self.address, self.next_bound))
            or self.inspected
            or self.ties
        ):
            raise ValueError("Address for a non-lift")


@dataclass(frozen=True)
class Emission:
    events: tuple[Event, ...]
    stop: str

    def __post_init__(self):
        if self.stop not in {"eos", "limit", "width"}:
            raise ValueError("Unknown stopping condition")
        if bool(self.events and self.events[-1].verb == net.HALT) != (self.stop == "eos") or any(
            k.verb == net.HALT for k in self.events[:-1]
        ):
            raise ValueError("Inconsistent termination")

    @property
    def size(self):
        return sum(k.size for k in self.events)


def collect(turns, limit):
    if not turns:
        raise ValueError("No decisions")
    table = (
        torch.stack([torch.stack([r.verb, r.logp, *r.pointer], dim=1) for r in turns], 1).cpu().numpy()
    )
    ink = torch.stack([r.stamp for r in turns], 1).cpu().numpy()
    results = []
    for i, sequence in enumerate(table):
        events = []
        stop = "limit"
        count = 0
        for j, (op, logp, left, right, a, total, bound, ties) in enumerate(sequence):
            if op == net.IGNORE:
                raise ValueError("Decision missing before termination")
            if op == net.LIFT:
                p = Event(
                    net.LIFT,
                    float(logp),
                    None,
                    int(left),
                    int(right),
                    float(a),
                    int(total),
                    None if bound == -math.inf else float(bound),
                    int(ties),
                )
            else:
                p = Event(
                    int(op),
                    float(logp),
                    ink[i, j].tobytes() if op == net.DRAW else None,
                    None,
                    None,
                    None,
                    0,
                    None,
                    0,
                )
            if count + p.size > limit:
                stop = "width"
                break
            events.append(p)
            count += p.size
            if p.verb == net.HALT:
                stop = "eos"
                break
        results.append(Emission(tuple(events), stop))
    return results


@torch.inference_mode()
def predict(writer, pixels, roles, *, maximum=128, width=4096, prefix=None, cache=True, full=False):
    """Predict additional events after an optional already committed visible prefix.

    Supply a Canvas of physical summaries without BOS or terminator. Source
    probabilities, readings and private glyph identifiers are never inputs.
    The response does not include the prefix itself.
    """
    if (
        writer.training
        or not isinstance(maximum, int)
        or isinstance(maximum, bool)
        or not 1 <= maximum <= writer.cfg.groups
        or not isinstance(width, int)
        or isinstance(width, bool)
        or not 1 <= width <= 4096
    ):
        raise ValueError("Use an evaluation model and bounded sizes")
    if (
        roles.ndim != 2
        or pixels.shape != (*roles.shape, net.EYE)
        or not 1 <= len(roles) <= 1024
        or pixels.device != roles.device
        or not torch.isfinite(pixels).all()
        or not ((roles >= 0) & (roles <= net.SOURCE_PAD)).all()
        or not (roles != net.SOURCE_PAD).any(1).all()
    ):
        raise ValueError("Supply complete source rows")
    stamps = (pixels[..., 128:].float() * 255).round()
    if not ((stamps >= 0) & (stamps <= 255)).all():
        raise ValueError("Invalid ink")
    stamps = stamps.byte()
    memory = writer.encode(pixels, roles)
    device = pixels.device
    history = fresh(len(roles), device)
    if prefix is not None:
        if (
            prefix.event.ndim != 2
            or prefix.event.size(0) != len(roles)
            or prefix.ink.shape != (*prefix.event.shape, 3, net.AREA)
            or prefix.width.shape != prefix.event.shape
            or prefix.event.size(1) + maximum > writer.cfg.groups
            or any(v.device != device for v in prefix)
            or not (
                (prefix.event == net.INK) | (prefix.event == net.LOOKUP) | (prefix.event == net.FIELD)
            ).all()
            or not (torch.isfinite(prefix.ink) & (prefix.ink >= 0) & (prefix.ink <= 1)).all()
            or not torch.where(
                prefix.event == net.INK, (prefix.width > 0) & (prefix.width <= 4096), prefix.width == 0
            ).all()
        ):
            raise ValueError("Invalid prefix")
        history = append(history, prefix)
    active = torch.ones(len(roles), dtype=torch.bool, device=device)
    count = torch.zeros_like(active, dtype=torch.long)
    steps = []
    past = None
    for k in range(maximum):
        h, past = writer.decode(memory, history, past=past if cache else None, cache=cache)
        turn = decide(writer, memory, h[:, -1:], active, full=full)
        steps.append(turn)
        if k + 1 == maximum:
            break
        commit = feed(stamps, turn)
        count += commit.width[:, 0]
        active = active & (turn.verb != net.HALT) & (count <= width)
        if not active.any():
            break
        history = commit if cache else append(history, commit)
    return collect(steps, width)
