"""Train with the same release, split law and batches in both feedback conditions."""

from __future__ import annotations
import math
import torch

from equisymbol.visual_dialogue import reattach as vision, network as n
from research.inline_glyphs import learn as paired
from research.visual_library import learn as original

BATCH = paired.BATCH
rate = paired.rate
order = paired.order


def initialize(trunk, arm, previous, steps, *, blocks=n.BLOCKS, rank=n.RANK):
    if arm not in vision.ARMS:
        raise ValueError(arm)
    net, op = paired.initialize(
        trunk, "split", previous, steps, blocks=blocks, rank=rank
    )
    net.condition = arm
    return net, op


def supervised(ids, rows, lengths):
    """The supplied image belongs to the context, not the supervised answer."""
    effective = []
    starts = []
    for x, q in zip(rows, lengths, strict=True):
        if x["supplied"]:
            if (
                x["task"] != "intervention"
                or x["y"][0] not in ids.pictures[: x["count"]]
                or x["photos"] != 1
            ):
                raise ValueError("Bad external prefix")
            effective.append(dict(x, y=x["y"][1:]))
            starts.append(q + 1)
        else:
            if x["task"] not in ("broad", "specific"):
                raise ValueError("Unidentified task")
            effective.append(x)
            starts.append(q)
    return effective, starts


def update(trunk, net, op, cache, groups, i, steps, *, blocks=n.BLOCKS):
    speed = rate(i, steps)
    for rate_factor, group in enumerate(op.param_groups, 1):
        group["lr"] = rate_factor * speed
    op.zero_grad(set_to_none=True)
    sums = torch.zeros(6, device=trunk.device, dtype=torch.float64)
    labels = 0
    requests = 0
    with net.active(trunk):
        for g in groups:
            rows, payload, lengths = original.get(trunk, cache, g)
            with vision.training(
                trunk, net.ids, rows, payload["input_ids"], net.condition
            ):
                state = n.encode(trunk, payload, blocks=blocks)
            rows, lengths = supervised(net.ids, rows, lengths)
            hidden = n.complete(trunk, state, payload["position_ids"], blocks=blocks)
            ce, stats = paired.loss(trunk, net, hidden, lengths, rows)
            (ce / BATCH).backward()
            sums += stats
            requests += len(rows)
            labels += sum(len(r["y"]) for r in rows)
            del state, hidden, ce, stats, payload, rows
    if requests != BATCH:
        raise ValueError("Incomplete update")
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True
    )
    op.step()
    values = torch.cat((sums, norm.reshape(1))).tolist()
    if not all(map(math.isfinite, values)):
        raise ArithmeticError("Unstable update")
    avg, raw, pc, correct, copied, photos, grad = values
    return dict(
        step=i,
        lr=speed,
        ce=avg / BATCH,
        token_nats=raw / labels,
        photo_nats=pc / photos,
        labels=labels,
        photos=int(photos),
        correct=int(correct),
        photo_correct=int(copied),
        norm=grad,
    )
