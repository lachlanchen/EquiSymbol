"""Balanced on titles and physical quotations. No backbone weights are optimized."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from equisymbol.visual_dialogue import network as n, prompt, library
from research.visual_dialogue import learn as parent, common as c

SEED = 1200360
WIDTH = 4096
STEPS = 1024
BATCH = 16
WARM = 64
RATE = 0.0001


def size(r):
    return parent.ceiling(len(r["ids"]) + len(r["y"]) - 1)


def batches(stream, turns, limit=WIDTH):
    """Group independently shuffled rows by length within the same operation."""
    batch = []
    for i in sorted(stream, key=lambda k: -size(turns[k])):
        if size(turns[i]) > limit:
            raise ValueError("One question cannot fit in the batch")
        if batch and size(turns[batch[0]]) * (len(batch) + 1) > limit:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def order(turns):
    # Both operations see the same eight questions on a step. Each epoch is
    # a single pass, normalized by the request, including its own end event.
    if len(turns) != STEPS * BATCH:
        raise ValueError("Unexpected enrolment")
    rng = np.random.Generator(np.random.PCG64(SEED))
    pool = {"sign": [], "word": []}
    for i in range(0, len(turns), 2):
        a, b = turns[i : i + 2]
        if (
            a["count"]
            or not b["count"]
            or a["planes"][0] != b["planes"][1]
            or any(a[k] != b[k] for k in ("rank", "j", "pool"))
        ):
            raise ValueError("Not the same pictured request")
        pool[a["pool"]].append(i)
    for group in pool.values():
        if len(group) != STEPS * 4:
            raise ValueError("Unbalanced data")
        rng.shuffle(group)
    plan = []
    for t in range(0, STEPS * 4, 4):
        selected = pool["sign"][t : t + 4] + pool["word"][t : t + 4]
        plan.append(
            [*batches(selected, turns), *batches([i + 1 for i in selected], turns)]
        )
    if sorted(i for groups in plan for group in groups for i in group) != list(
        range(len(turns))
    ):
        raise ValueError("Did not cover the entire corpus once")
    return plan


def summary(turns, plan):
    lengths = [len(g) * max(size(turns[i]) for i in g) for step in plan for g in step]
    return dict(
        steps=len(plan),
        batches=len(lengths),
        total=sum(lengths),
        max=max(lengths),
        digest=c.digest(c.orjson.dumps(plan)),
    )


def rate(step):
    if not 1 <= step <= STEPS:
        raise ValueError("Update outside the registered run")
    if step <= WARM:
        return RATE * step / WARM
    return RATE * (0.55 + 0.45 * math.cos(math.pi * (step - WARM) / (STEPS - WARM)))


def initialize(trunk, *, blocks=n.BLOCKS, rank=n.RANK):
    torch.manual_seed(SEED)
    delta = n.Update(trunk, blocks=blocks, rank=rank).to(trunk.device)
    op = torch.optim.AdamW(
        delta.parameters(),
        lr=rate(1),
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=trunk.device.type == "cuda",
    )
    return delta, op


def get(trunk, cache, group):
    rows = [cache.turns[k] for k in group]
    queries = [cache.prompt(row) for row in rows]
    payload, lengths, _ = prompt.batch(
        trunk, queries, device=trunk.device, completion=[r["y"] for r in rows], pad_to=8
    )
    if payload["input_ids"].numel() > WIDTH:
        raise ArithmeticError("Unregistered padded width")
    return rows, payload, lengths


def loss(trunk, states, lengths, rows, digits):
    """One nonempty homogeneous microbatch. Teacher actions exclude hidden roles."""
    local = bool(rows[0]["count"])
    if (
        len(states) != len(rows)
        or any(local != bool(r["count"]) for r in rows)
        or len(digits) != 10
        or len(set(digits)) != 10
    ):
        raise ValueError("Bad action set or mixed operations")
    indices = []
    labels = []
    allowed = []
    scale = []
    for i, (q, r) in enumerate(zip(lengths, rows, strict=True)):
        y = r["y"]
        if not y or q <= 0 or q + len(y) - 1 > states.shape[1]:
            raise ValueError("Outside teacher-forcing positions")
        k = i * states.shape[1] + q - 1
        indices.extend(range(k, k + len(y)))
        scale.extend([1.0 / len(y)] * len(y))
        if local:
            address = [digits.index(t) for t in y]
            if (
                not 1 <= r["count"] <= 9
                or address[-1] != 0
                or 0 in address[:-1]
                or max(address) > r["count"]
            ):
                raise ValueError("Absent mark or illegal termination")
            labels.extend(address)
            allowed.extend([r["count"]] * len(address))
        else:
            if y[-1] != prompt.END or any(not 0 <= j < prompt.PAD for j in y[:-1]):
                raise ValueError("Unrepresentable headword")
            labels.extend(y[:-1])
            labels.append(prompt.PAD + 1)

    def tensor(xs):
        return torch.as_tensor(xs, device=states.device)

    h = states.flatten(0, 1)[tensor(indices)]
    if local:
        z = library.score(trunk, tensor(digits), h)
        invisible = (
            torch.arange(10, device=z.device).view(1, -1) > tensor(allowed)[:, None]
        )
        z = z.masked_fill(invisible, -torch.inf)
    else:
        z = parent.panel_logits(n.projector(trunk, h)).float()
    y = tensor(labels)
    ce = F.cross_entropy(z, y, reduction="none")
    return (
        (ce * tensor(scale)).sum(),
        ce.sum().detach(),
        (z.argmax(-1) == y).sum().detach(),
    )


def update(trunk, delta, op, cache, step, number, *, blocks=n.BLOCKS):
    op.param_groups[0]["lr"] = lr = rate(number)
    op.zero_grad(set_to_none=True)
    sums = torch.zeros((2, 3), device=trunk.device, dtype=torch.float64)
    counts = [0, 0]
    labels = [0, 0]
    with delta.apply_to(trunk):
        for group in step:
            rows, payload, lengths = get(trunk, cache, group)
            state = n.encode(trunk, payload, blocks=blocks)
            hidden = n.complete(trunk, state, payload["position_ids"], blocks=blocks)
            ce, token, hits = loss(trunk, hidden, lengths, rows, cache.digits)
            (ce / BATCH).backward()
            a = int(bool(rows[0]["count"]))
            counts[a] += len(group)
            labels[a] += sum(len(x["y"]) for x in rows)
            sums[a] += torch.stack([ce.detach(), token, hits.float()]).double()
            del rows, payload, state, hidden, ce, token, hits
    if counts != [BATCH // 2] * 2:
        raise ValueError("Partial update")
    norm = torch.nn.utils.clip_grad_norm_(
        delta.parameters(), 1.0, error_if_nonfinite=True
    )
    op.step()
    s = torch.cat([sums.flatten(), norm.double().reshape(1)]).tolist()
    if not all(map(math.isfinite, s)):
        raise ArithmeticError("Unstable training")
    result = dict(step=number, lr=lr, norm=s[-1])
    for a, k in enumerate(("title", "page")):
        result[k] = dict(
            ce=s[a * 3] / counts[a],
            token_nats=s[a * 3 + 1] / labels[a],
            correct=int(s[a * 3 + 2]),
            labels=labels[a],
        )
    return result
