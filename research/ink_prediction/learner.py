"""Matched updates on a frozen prefix, with the original untied output table."""

import math
from collections import Counter

import torch
from equisymbol.visual_dialogue import ink_prediction as k, network as n, prompt
from research.visual_dialogue import common as c, learn
from . import study as s

CHUNK = 128
WIDTH = 4096
LOGITS = 151936
NAMES = (
    "ce",
    "nats",
    "one",
    "two",
    "four",
    "complete",
    "certified",
    "contradicted",
    "correct",
    "mass",
)


def order(turns):
    seq = learn.plan(turns)
    stats = learn.summary(turns, seq)
    assert stats["steps"] == 2048 and stats["responses"] == 589192
    return seq, stats


def hierarchy(arm, device):
    if arm not in s.TRAINED:
        raise ValueError(arm)
    if arm == "answer":
        return None
    assert s.SEED == k.SEED
    return k.Hierarchy.load(shuffle=arm == "shuffle", device=device)


def table(x):
    return c.digest(x.cpu().contiguous().numpy().astype("<i8", copy=False).tobytes())


def describe(levels):
    if levels is None:
        return {}
    return dict(
        order=table(levels.order),
        groups=[
            dict(
                labels=table(g.key),
                sizes=table(g.sizes),
                n=g.count,
                maximum=int(g.sizes.max()),
                singletons=int((g.sizes == 1).sum()),
            )
            for g in levels.groups
        ],
        depth=Counter(str(i) for i in levels.singletons.tolist()),
    )


def places(width, starts, answers, device):
    """Select precisely the sites *preceding* the labels, including the stop."""
    where = []
    y = []
    weight = []
    for i, (q, labels) in enumerate(zip(starts, answers, strict=True)):
        if (
            q < 1
            or not labels
            or q - 1 + len(labels) > width
            or labels[-1] != prompt.END
        ):
            raise ValueError("Invalid causal address")
        where.extend(range(i * width + q - 1, i * width + q - 1 + len(labels)))
        y.extend(labels[:-1])
        y.append(prompt.PAD + 1)
        weight.extend([1 / len(labels)] * len(labels))
    return (
        torch.tensor(where, device=device),
        torch.tensor(y, device=device),
        torch.tensor(weight, dtype=torch.float64, device=device),
    )


def select(states, starts, answers):
    assert len(states) == len(starts) and states.ndim == 3
    where, y, w = places(states.shape[1], starts, answers, states.device)
    return states.flatten(0, 1).index_select(0, where), y, w


def classifier(net):
    w = net.lm_head.weight
    if (
        tuple(w.shape) != (LOGITS, WIDTH)
        or w.requires_grad
        or net.lm_head.bias is not None
    ):
        raise ValueError("Wrong classification geometry")
    if w.data_ptr() == net.model.language_model.embed_tokens.weight.data_ptr():
        raise ValueError("Expected the distinct 8B classifier")
    return net.lm_head


def suffix_only(net):
    """Evict only modules whose exact activations are already stored."""
    trunk = net.model
    head = classifier(net)
    gpu = head.weight.device
    stack = trunk.language_model.layers
    cut = n.cut_index(trunk, n.BLOCKS)
    assert cut == 26
    for layer in [trunk.visual, trunk.language_model.embed_tokens, *stack[:cut]]:
        layer.to("meta")
    torch.cuda.empty_cache()
    assert all(p.device == gpu for p in head.parameters())
    return sum(p.numel() for p in net.parameters() if p.device == gpu)


def logits(head, x):
    return learn.panel_logits(head(x))


@torch.no_grad()
def backproject(head, x, teacher, labels, weights, levels):
    """One per-answer normalized gradient through the frozen output projection."""
    dx = torch.empty_like(x)
    total = torch.zeros(len(NAMES), device=x.device, dtype=torch.float64)
    for i in range(0, len(x), CHUNK):
        p = slice(i, i + CHUNK)
        teacher_logits = logits(head, teacher[p]) if levels is not None else None
        metric, g = k.values_and_gradient(
            logits(head, x[p]), teacher_logits, labels[p], levels
        )
        ce = metric["ce"]
        w = weights[p]
        total[0] += ce.dot(w)
        total[1] += ce.sum()
        total[8] += metric["correct"].sum()
        if levels is not None:
            total[2:6] += (metric["levels"] * w[:, None]).sum(0)
            total[6] += metric["certified"].sum()
            total[7] += metric["contradicted"].sum()
            total[9] += metric["teacher_target"].sum()
        g.mul_(w[:, None] / learn.EFFECTIVE)
        full = x.new_zeros((len(g), LOGITS))
        full[:, : prompt.PAD + 1] = g[:, :-1]
        full[:, prompt.END] = g[:, -1]
        dx[p] = full @ head.weight
        del g, full, teacher_logits, metric
    return dx, total


def step(net, delta, op, stream, levels, number):
    lr = learn.rate(number)
    op.param_groups[0]["lr"] = lr
    op.zero_grad(set_to_none=True)
    head = classifier(net)
    total = torch.zeros(len(NAMES), device=head.weight.device, dtype=torch.float64)
    rows = sites = 0
    with delta.apply_to(net.model):
        for x, pos, teacher, starts, labels in stream:
            states = n.complete(net.model, x, pos)
            top, y, w = select(states, starts, labels)
            dx, m = backproject(head, top, teacher, y, w, levels)
            top.backward(dx)
            rows += len(starts)
            sites += len(top)
            total += m
            del x, pos, teacher, states, top, dx, m
    if rows != learn.EFFECTIVE:
        raise ValueError("Incomplete update")
    norm = torch.nn.utils.clip_grad_norm_(
        delta.parameters(), 1.0, error_if_nonfinite=True
    )
    op.step()
    values = torch.cat([total, norm.detach().double().reshape(1)]).tolist()
    if not all(math.isfinite(n) for n in values) or values[7]:
        raise ArithmeticError("Invalid prediction gradient or certificate")
    numbers = dict(zip(NAMES, values[:-1], strict=True))
    for key in ("ce", "one", "two", "four", "complete"):
        numbers[key] /= rows
    return dict(step=number, labels=sites, lr=lr, norm=values[-1], **numbers)
