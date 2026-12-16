"""Keep several possible continuations of *the same* anonymous ink prefix.

The verb and the source interval remain greedy. Only a decision to draw
can branch. Each surviving hypothesis carries its own picture feedback,
attention cache, widths, conditional cost, and genuine ending status.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import NamedTuple

import torch
from radial import glyph_law as law, stream_written_page as page
from radial import stream_visible_reply as net, stream_visible_steps as step


class ListOfMarks(NamedTuple):
    indices: torch.Tensor
    nats: torch.Tensor
    groups: torch.Tensor


def _best(values, n):
    # Earlier column wins ties. Sorting only a maximum is costly for the greedy check.
    if n == 1:
        return values.max(-1, keepdim=True)
    ordered = values.argsort(dim=-1, descending=True, stable=True)[..., :n]
    return values.gather(-1, ordered), ordered


def _width(k):
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 8:
        raise ValueError("Use one to eight paths")


def shortlist(head, vectors, k, *, audit=None):
    """Top k by native raw score, then bank order. Nats are nonnegative costs.

    The direct kth mark is a lower bound on the global kth score.
    A group at that score must survive even if all its mass is in a
    single leaf. Within one group we sort after addition to the root
    logit to preserve binary ties. Invalid final slots get no mass.
    """
    _width(k)
    if vectors.ndim != 2 or vectors.shape[-1] != law.WIDTH:
        raise ValueError("Expected drawing features")
    if isinstance(head, law.Dense):
        x = head.rows(vectors).float()
        _, i = _best(x, k)
        v = x.double().log_softmax(-1).gather(-1, i)
        return ListOfMarks(i, -v, torch.zeros_like(i[:, 0]))
    if not isinstance(head, law.Shared):
        raise TypeError("Need the Shared or Dense categorical head")

    root = head.root(vectors).float() + head.bias
    proj = head.project(vectors)
    direct, d_id = _best(root[:, : law.DIRECT], k)
    mask = root[:, law.DIRECT :] >= direct[:, -1:]
    row, g = torch.where(mask)
    retained = mask.sum(-1)
    if not len(row):
        i = d_id
        v = root.double().log_softmax(-1).gather(-1, i)
    else:
        local = head.inside(proj[row], g)
        raw = local.log_softmax(-1) + root[row, law.DIRECT + g, None]
        values, pos = _best(raw, k)
        # Flatten in bank-group order. Ties within a group are already in slot order.
        tail = root.new_full((len(vectors), head.groups, k), -torch.inf)
        tail[row, g] = values
        _, path = _best(torch.cat((direct, tail.flatten(1)), 1), k)
        # Select the conditional addresses and log probabilities for only these candidates.
        f = pos.new_zeros(tail.shape)
        f[row, g] = pos
        at = (path - k).clamp_min(0)
        which = at // k
        slot = f.flatten(1).gather(1, at)
        i = torch.where(
            path < k, d_id.gather(1, path.clamp_max(k - 1)), law.DIRECT + which * law.FAN + slot
        )
        root_id = torch.where(path < k, i, law.DIRECT + which)
        coarse = root.double().log_softmax(-1).gather(-1, root_id)
        nested = torch.zeros_like(tail, dtype=torch.float64)
        nested[row, g] = local.double().log_softmax(-1).gather(-1, pos)
        v = coarse + torch.where(path < k, 0.0, nested.flatten(1).gather(1, at))
    if audit is not None:
        audit(head, vectors, root, proj, i, v)
    return ListOfMarks(i, -v, retained)


@dataclass(frozen=True)
class Outcome:
    emission: step.Emission
    cost: float
    normalized: float
    steps: int
    live_paths: int
    evaluated_paths: int
    draws: int
    inspected_groups: int
    possible_groups: int
    all_inspected: int
    all_possible: int


def _options(writer, memory, h, live, k, audit):
    """As in the original writer, the source interval is conditional on a LIFT."""
    scores = writer.verbs(memory, h)[:, 0].float()
    scores[:, net.LIFT] = scores[:, net.LIFT].masked_fill(~memory.cells.any(1), -torch.inf)
    value, verb = scores.log_softmax(-1).max(1)
    probs = scores.double().log_softmax(-1).gather(1, verb[:, None])
    verb = verb.masked_fill(~live, net.HALT)
    pointer = step.Address(
        *(
            torch.zeros_like(verb, dtype=t)
            for t in (torch.long, torch.long, torch.double, torch.long, torch.double, torch.long)
        )
    )
    lifts = torch.where(verb == net.LIFT)[0]
    if len(lifts):
        bounds = step.address(writer, step.take(memory, lifts), h.index_select(0, lifts))
        for dest, items in zip(pointer, bounds, strict=True):
            dest.index_copy_(0, lifts, items)
    offers = shortlist(writer.paint, writer.stroke(h[:, 0]), k, audit=audit)
    drawing = verb.eq(net.DRAW)
    address = pointer.log_probability
    costs = torch.where(drawing[:, None], offers.nats, -address[:, None]) - probs
    costs = costs.masked_fill(~live[:, None], 0.0)
    if k > 1:
        costs[:, 1:] = costs[:, 1:].masked_fill(~drawing[:, None], torch.inf)
    torch._assert_async((torch.isfinite(costs[:, 0]) & (costs[:, 0] >= 0)).all(), "Nonfinite path score")
    return verb, value, pointer, offers, costs


def _rank(nats, n):
    return nats / ((n.double() + 5.0) / 6.0) ** 0.6


def _validate(writer, pixels, roles, k, maximum, width, prefix):
    _width(k)
    if writer.training or not isinstance(writer.paint, (law.Shared, law.Dense)):
        raise ValueError("Use a categorical writer in evaluation mode")
    if (
        isinstance(maximum, bool)
        or not isinstance(maximum, int)
        or not 1 <= maximum <= writer.cfg.groups
        or isinstance(width, bool)
        or not isinstance(width, int)
        or not 1 <= width <= 4096
    ):
        raise ValueError("Invalid generation limits")
    if (
        roles.ndim != 2
        or pixels.shape != (*roles.shape, net.EYE)
        or not 1 <= len(roles) * k <= 1024
        or roles.numel() * k > 524288
        or pixels.device != roles.device
        or not torch.isfinite(pixels).all()
        or not ((roles >= 0) & (roles <= net.SOURCE_PAD)).all()
        or not (roles != net.SOURCE_PAD).any(1).all()
    ):
        raise ValueError("Use complete visual pages in smaller batches")
    stamps = (pixels[..., 128:].float() * 255).round()
    if not ((stamps >= 0) & (stamps <= 255)).all():
        raise ValueError("Invalid picture data")
    if prefix is not None:
        if (
            prefix.event.ndim != 2
            or prefix.event.size(0) != len(roles)
            or prefix.ink.shape != (*prefix.event.shape, 3, net.AREA)
            or prefix.width.shape != prefix.event.shape
            or prefix.event.size(1) + maximum > writer.cfg.groups
            or any(v.device != pixels.device for v in prefix)
            or not (
                (prefix.event == net.INK) | (prefix.event == net.LOOKUP) | (prefix.event == net.FIELD)
            ).all()
            or not (torch.isfinite(prefix.ink) & (prefix.ink >= 0) & (prefix.ink <= 1)).all()
            or not torch.where(
                prefix.event == net.INK, (prefix.width > 0) & (prefix.width <= 4096), prefix.width == 0
            ).all()
        ):
            raise ValueError("Use a legal prefix and leave room for the new events")
    return stamps.byte()


def _pick(turn, index):
    return step.Turn(
        turn.verb[index],
        turn.logp[index],
        turn.stamp[index],
        step.Address(*(v[index] for v in turn.pointer)),
    )


def _trace(turns, parents, b, k, width, device):
    # Backtrack all winning paths with a single host transfer for parent addresses.
    batched = torch.stack(parents).cpu().reshape(len(turns), b * k)
    current = torch.arange(b) * k
    selected = []
    for ties in reversed(batched):
        selected.append(current)
        current = ties.index_select(0, current)
    rows = torch.stack(selected[::-1]).to(device)
    return step.collect([_pick(turn, idx) for turn, idx in zip(turns, rows, strict=True)], width)


@torch.inference_mode()
def search(
    writer, pixels, roles, *, paths=4, maximum=128, width=4096, prefix=None, cache=True, audit=None
):
    """Decode a batch of pages. A stopped path keeps its own cost and length.

    Failed and capped winners are returned exactly as such. Sorting across
    different prefixes uses negative log probability divided by the length
    penalty. With one path there is no change to the greedy decision rule.
    """
    k = paths
    stamps = _validate(writer, pixels, roles, k, maximum, width, prefix)
    b = len(roles)
    device = pixels.device
    memory = writer.encode(pixels, roles)
    history = step.fresh(b, device)
    if prefix is not None:
        history = step.append(history, prefix)
    # Do not duplicate beams on entry. Extra slots can be vacant until an actual drawing.
    offset = torch.arange(b, device=device)
    cost = torch.zeros(b, dtype=torch.double, device=device)
    done = torch.zeros(b, dtype=torch.bool, device=device)
    count = torch.zeros(b, dtype=torch.long, device=device)
    n = count
    tallies = count.new_zeros((b, 4))
    available = 1
    past = None
    turns, parents = [], []
    for j in range(maximum):
        h, layer = writer.decode(memory, history, past=past, cache=cache)
        active = (~done) & torch.isfinite(cost)
        op, lp, pointer, marks, extra = _options(writer, memory, h[:, -1:], active, k, audit)
        drawn = op.eq(net.DRAW)
        tallies += (
            torch.stack((active.long(), drawn.long(), marks.groups * drawn, marks.groups), 1)
            .reshape(b, available, 4)
            .sum(1)
        )
        # Paths which already ended have one legal continuation of zero cost.
        new = cost[:, None] + extra
        length = n + active.long()
        criterion = _rank(new, length[:, None])
        if k == 1:
            parent = offset
            where = offset * 0
            cost = new[:, 0]
        else:
            flat = criterion.reshape(b, -1)
            use = flat.argsort(dim=-1, stable=True)[:, :k]
            parent = (offset[:, None] * available + use // k).flatten()
            where = use.flatten() % k
            cost = new[parent, where]
        op = op[parent]
        ink = writer.paint.bank[marks.indices[parent, where]].masked_fill((op != net.DRAW)[:, None], 0)
        turn = step.Turn(op, lp[parent], ink, step.Address(*(v[parent] for v in pointer)))
        parents.append(parent)
        turns.append(turn)
        n = length[parent]
        if j == 0 and k > 1:
            memory = step.take(memory, parent)
            stamps = stamps[parent]
            available = k
        commit = step.feed(stamps, turn)
        count = count[parent] + commit.width[:, 0]
        done = (turn.verb == net.HALT) | (count > width) | ~torch.isfinite(cost)
        if j + 1 == maximum or done.all():
            break
        if cache:
            past = (
                layer
                if k == 1
                else tuple(tuple(t.index_select(0, parent) for t in pair) for pair in layer)
            )
            history = commit
        else:
            history = step.append(net.Canvas(*(v[parent] for v in history)), commit)
    result = _trace(turns, parents, b, k, width, device)
    scaled = _rank(cost, n)
    values = torch.stack((cost[::k], scaled[::k]), 1).tolist()
    groups = getattr(writer.paint, "groups", 0)
    evaluated = 1 + (len(turns) - 1) * k
    return [
        Outcome(
            r,
            raw,
            norm,
            len(turns),
            alive,
            evaluated,
            draws,
            expanded,
            groups * draws,
            total,
            groups * evaluated,
        )
        for r, (raw, norm), (alive, draws, expanded, total) in zip(
            result, values, tallies.tolist(), strict=True
        )
    ]


class _PerPage(page.Writer):
    def __init__(self, w, k):
        super().__init__(w.camera, w.model, w.spec)
        self.paths = k

    @torch.inference_mode()
    def write(self, source, *, prefix=(), full=False, **options):
        if full:
            raise ValueError("Use the original greedy interface for exhaustive address diagnostics")
        seen = page.observe(self.camera, [source], self.device)
        initial = page.feedback(self.camera, prefix, self.device)
        (result,) = search(self.model, *seen, paths=self.paths, prefix=initial, **options)
        return page.Answer.render(source, result.emission)

    @torch.inference_mode()
    def write_batch(self, pages, **options):
        seen = page.observe(self.camera, pages, self.device)
        result = search(self.model, *seen, paths=self.paths, **options)
        return [page.Answer.render(p, r.emission) for p, r in zip(pages, result, strict=True)]


def branch(pipeline, paths=4):
    """Use a bounded drawing search in a separate view of a loaded ink writer.

    Example: branch(pipe, 4).write(question, source, history=earlier).
    The base pipeline keeps its greedy decoder. The two share model tensors.
    """
    from .continuation import Continuation

    _width(paths)
    if not isinstance(pipeline, Continuation):
        raise TypeError("Use a visual writer from equisymbol.writer.load")
    pen = copy(pipeline.writer)
    if not isinstance(pen.writer.model.paint, (law.Shared, law.Dense)):
        raise TypeError("Need a categorical writer")
    pen.writer = _PerPage(pen.writer, paths)
    return Continuation(pen, device=pipeline.device, layer=pipeline.layer, pages=pipeline.pages)
