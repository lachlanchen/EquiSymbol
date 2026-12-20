"""Fixed training order, one conditional answer law and a signed prediction objective."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np
import torch
import torch.nn.functional as F

from equisymbol.visual_dialogue import prompt, network as n
from . import common as c

EFFECTIVE = 16
MAX_POSITIONS = 4096
MAX_ANSWERS = 384
STEPS = 2048
PARTS = 8
WINDOW = 256
WARM = 96
COEFFICIENT = 0.12
TAU = 0.04
CODE = c.R / "learn.py"


@dataclass(frozen=True)
class Sizes:
    width: int
    teacher: int
    scores: int
    count: int

    @property
    def tokens(self):
        return self.count * max(self.width, self.teacher)


def ceiling(n, unit=8):
    return (n + unit - 1) // unit * unit


def size(rows):
    a = max(len(r["student"]["ids"]) + len(r["y"]) - 1 for r in rows)
    return Sizes(
        ceiling(a),
        max(len(r["teacher"]["ids"]) for r in rows),
        sum(len(r["y"]) for r in rows),
        len(rows),
    )


def split(pairs, sizes, limit):
    groups = []
    current = []
    a = b = 0
    for j in pairs:
        i = int(j)
        w = max(sizes[i].width, sizes[i].teacher)
        k = sizes[i].scores
        if 2 * w > limit or k > MAX_ANSWERS:
            raise ValueError("One training pair exceeds the device plan")
        if max(a, w) * (len(current) + 2) > limit or b + k > MAX_ANSWERS:
            groups.append(tuple(current))
            current = []
            a = b = 0
        current.extend((2 * i, 2 * i + 1))
        a = max(a, w)
        b += k
    assert current
    groups.append(tuple(current))
    return tuple(groups)


def plan(data, limit=MAX_POSITIONS):
    if len(data) % EFFECTIVE or not data:
        raise ValueError("A complete update consists of sixteen requests")
    sizes = []
    for i in range(0, len(data), 2):
        r, s = data[i : i + 2]
        if (
            r["pair"] != s["pair"]
            or r["pair"] != i // 2
            or (r["row"], s["row"]) != (i, i + 1)
        ):
            raise ValueError("Pair order changed")
        sizes.append(size([r, s]))
    g = np.random.Generator(np.random.PCG64(c.SEED))
    order = g.permutation(len(sizes))
    result = []
    u = EFFECTIVE // 2
    for k in range(0, len(order), WINDOW):
        window = sorted(
            order[k : k + WINDOW], key=lambda j: max(sizes[j].width, sizes[j].teacher)
        )
        result.extend(
            split(window[j : j + u], sizes, limit) for j in range(0, len(window), u)
        )
    seq = [result[j] for j in g.permutation(len(result))]
    assert sorted(i for step in seq for block in step for i in block) == list(
        range(len(data))
    )
    return seq


def summary(data, sequence):
    measures = []
    for t, step in enumerate(sequence):
        for j, block in enumerate(step):
            m = size([data[i] for i in block])
            measures.append([t, j, m.count, m.width, m.teacher, m.scores, m.tokens])
    z = np.asarray(measures, dtype=np.int64)
    assert np.all(np.bincount(z[:, 0], z[:, 2]) == EFFECTIVE)
    return dict(
        steps=len(sequence),
        blocks=len(z),
        digest=c.digest(c.orjson.dumps(sequence)),
        padded_positions=int(z[:, 2] @ z[:, 3]),
        responses=int(z[:, 5].sum()),
        maxima={
            k: list(map(int, z[z[:, i].argmax(), :2]))
            for i, k in enumerate(
                ("prompt_and_answer", "teacher", "labels", "positions"), 3
            )
        },
    )


def digest(weights):
    h = sha256()
    for k, v in sorted(weights.items()):
        h.update(k.encode() + b"\0")
        h.update(v.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def initialization(trunk, **kwargs):
    torch.manual_seed(c.SEED)
    delta = n.Update(trunk, **kwargs).to(trunk.device)
    op = torch.optim.AdamW(
        delta.parameters(),
        lr=rate(1),
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=trunk.device.type == "cuda",
    )
    return delta, op


def rate(step):
    if not 1 <= step <= STEPS:
        raise ValueError("Invalid update")
    if step <= WARM:
        return 0.000075 * step / WARM
    return 0.000075 * (0.55 + 0.45 * math.cos(math.pi * (step - WARM) / (STEPS - WARM)))


def difference(students, teachers):
    if students.shape != teachers.shape or students.ndim != 2 or len(students) % 2:
        raise ValueError("Need adjacent pairs with aligned target shapes")

    def directions(h):
        z = F.normalize(h.float(), dim=-1)
        return z[0::2] - z[1::2]

    x = directions(students)
    y = directions(teachers.detach())
    squared = y.square().sum(-1)
    penalty = (x - y).square().sum(-1) / (TAU + squared)
    return penalty, squared


def panel_logits(z):
    # Content, reserved stop 151643 and reserved close 151645.
    return torch.cat(
        (z[..., : prompt.PAD + 1], z[..., prompt.END : prompt.END + 1]), dim=-1
    )


def costs(trunk, states, lengths, labels, teacher):
    """Token average within each answer, then an equal vote per request."""
    B = len(lengths)
    if B != len(labels) or B != len(states) or B != len(teacher):
        raise ValueError("Inconsistent number of requests")
    where = []
    weight = []
    valid = []
    first = []
    for i, (q, y) in enumerate(zip(lengths, labels, strict=True)):
        if (
            q < 1
            or not y
            or y[-1] != prompt.END
            or q + len(y) - 1 > states.shape[1]
            or any(not 0 <= j < prompt.PAD for j in y[:-1])
        ):
            raise ValueError("Illegal supervision positions")
        a = i * states.shape[1] + q - 1
        first.append(a)
        where.extend(range(a, a + len(y)))
        valid.extend(y[:-1])
        valid.append(prompt.PAD + 1)
        weight.extend([1.0 / len(y)] * len(y))

    def tensor(items):
        return torch.as_tensor(items, device=states.device)

    flat = states.flatten(0, 1)
    z = n.projector(trunk, flat[tensor(where)])
    ce = F.cross_entropy(panel_logits(z).float(), tensor(valid), reduction="none")
    penalty, norm = difference(flat[tensor(first)], teacher)
    return (ce * tensor(weight)).sum(), penalty.sum() * 2, norm.sum() * 2, ce.sum()


def step_loss(values, kind):
    if kind not in c.ARMS[1:]:
        raise ValueError("Unknown arm")
    ce, dist, _, _ = values
    return (ce + (COEFFICIENT * dist if kind == "predict" else 0.0)) / EFFECTIVE


def update(trunk, delta, op, stream, kind, number, *, blocks=n.BLOCKS):
    lr = rate(number)
    op.param_groups[0]["lr"] = lr
    op.zero_grad(set_to_none=True)
    totals = torch.zeros(4, device=trunk.device, dtype=torch.float64)
    sample = decisions = 0
    with delta.apply_to(trunk):
        for x, pos, teacher, starts, labels in stream:
            states = n.complete(trunk, x, pos, blocks=blocks)
            values = costs(trunk, states, starts, labels, teacher)
            step_loss(values, kind).backward()
            totals += torch.stack([z.detach() for z in values]).double()
            sample += len(starts)
            decisions += sum(map(len, labels))
            del states, values, x, pos, teacher
    if sample != EFFECTIVE:
        raise ValueError("Require full paired updates")
    norm = torch.nn.utils.clip_grad_norm_(
        delta.parameters(), 1.0, error_if_nonfinite=True
    )
    op.step()
    numbers = torch.cat((totals, norm.detach().double().view(1))).tolist()
    if not all(math.isfinite(z) for z in numbers):
        raise FloatingPointError("Nonfinite training state")
    return {
        "step": number,
        "lr": lr,
        "ce": numbers[0] / sample,
        "contrast": numbers[1] / sample,
        "signal": numbers[2] / sample,
        "token_nats": numbers[3] / decisions,
        "labels": decisions,
        "norm": numbers[4],
    }


def freeze(trunk, cache, group, *, blocks=n.BLOCKS):
    samples = [cache.turns[i] for i in group]
    y = [x["y"] for x in samples]
    args, q, _ = prompt.batch(
        trunk,
        [cache.prompt(t["student"]) for t in samples],
        device=trunk.device,
        completion=y,
        pad_to=8,
    )
    # Labels are passed only to student teacher-forcing. The teacher's input
    # never includes the "y" field.
    target = n.targets(trunk, [cache.prompt(t["teacher"]) for t in samples])
    return n.encode(trunk, args, blocks=blocks), args["position_ids"], target, q, y
