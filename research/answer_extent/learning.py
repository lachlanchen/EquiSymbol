"""One paired traversal. Alignment is to the end of the prompt, not a label token."""

import math
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F

from equisymbol.visual_dialogue import network, prompt
from research.visual_dialogue import learn, common as c
from research.twin_print import engine, draw, pairs
from research.ink_prediction import learner
from research.question_contrast import learning as core
from . import study as s, reenter

BUDGET = 4096
NAMES = ("bare", "own")


def existing(pin):
    meta = s.read("reentry", pin)
    data = s.read("data", meta["data"])
    return data, meta


def binding(meta, *extra):
    return meta["bindings"] | s.bind(
        s.path("reentry"),
        s.R / "learning.py",
        c.M / "network.py",
        c.M / "surface.py",
        c.R / "learn.py",
        c.R / "fit.py",
        "research/question_contrast/learning.py",
        "research/ink_prediction/learner.py",
        "research/reading_rotation/precision.py",
        "research/stream_runtime.py",
        engine.prior.trained("plane"),
        engine.prior.path("fit-plane"),
        *extra,
    )


def rate(k):
    if not 1 <= k <= s.STEPS:
        raise ValueError(k)
    if k <= 24:
        return 0.000075 * k / 24
    return 0.000075 * (0.55 + 0.45 * math.cos(math.pi * (k - 24) / (s.STEPS - 24)))


def init(net):
    torch.manual_seed(s.SEED)
    u = network.Update(net.model, rank=s.RANK).to(net.device)
    op = torch.optim.AdamW(
        u.parameters(),
        lr=rate(1),
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        fused=net.device.type == "cuda",
    )
    return u, op


def lessons(data, meta):
    rows = reenter.visits(meta)
    spec = s.base.read("pairs", data["course"])
    source = c.consume(pairs.FITTING, spec["files"][pairs.FITTING.name])
    out = []
    for i, record in enumerate(source):
        article = []
        for j, q in enumerate(record["examples"]):
            y = q["labels"]
            assert 1 < len(y) <= 128 and y[-1] == prompt.END
            for k, face in enumerate(draw.LAYOUTS):
                n = 4 * i + 2 * j + k
                t = rows[n]
                assert (
                    t["row"],
                    t["panel"],
                    t["article"],
                    t["question"],
                    t["layout"],
                    t["id"],
                ) == (n, "train", i, j, face, record["id"])
                for variant in NAMES:
                    view = t[variant]
                    article.append(
                        dict(
                            row=n,
                            manner=variant,
                            turn=view,
                            target=y,
                            width=len(view["ids"]) + len(y) - 1,
                        )
                    )
        assert len(article) == 8
        out.append(article)
    assert len(out) == 649 and all(x["panel"] != "train" for x in rows[s.FITTING :])
    return out


def batches(rows):
    order = np.random.default_rng(s.SEED).permutation(len(rows))
    return [
        [u for j in order[i : i + 2] for u in rows[j]] for i in range(0, len(rows), 2)
    ]


def parts(batch):
    group = []
    for r in sorted(batch, key=lambda x: -x["width"]):
        if not 0 < r["width"] <= BUDGET:
            raise ValueError("Outside the causal window")
        if group and (len(group) + 1) * group[0]["width"] > BUDGET:
            yield group
            group = []
        group.append(r)
    if group:
        yield group


def summary(visits):
    return dict(
        steps=len(visits),
        schedule=c.digest(
            c.orjson.dumps([[(r["row"], r["manner"]) for r in b] for b in visits])
        ),
        readings=Counter(r["manner"] for b in visits for r in b),
        widest=max(r["width"] for b in visits for r in b),
        positions=sum(r["width"] for b in visits for r in b),
        padded=sum(
            group[0]["width"] * len(group) for b in visits for group in parts(b)
        ),
        labels=sum(len(r["target"]) for b in visits for r in b),
    )


def piece(net, cache, r):
    prompts = [cache.prompt(x["turn"]) for x in r]
    y = [x["target"] for x in r]
    args, lengths, _ = prompt.batch(net.model, prompts, device=net.device, completion=y)
    assert args["input_ids"].numel() <= BUDGET
    for j, (n, t, z) in enumerate(zip(lengths, prompts, y, strict=True)):
        assert (
            len(t.ids) == n
            and args["input_ids"][j, : n + len(z) - 1].tolist() == list(t.ids) + z[:-1]
        )
    frozen = network.encode(net.model, args)
    if frozen.requires_grad or frozen.dtype != torch.bfloat16:
        raise ArithmeticError("Unexpected prefix")
    states = core.suffix(net.model, frozen, args["position_ids"])
    h, labels, w = learner.select(states, lengths, y)
    # Process long answers in pieces without changing their weight. The vocabulary
    # head is frozen. Return the true cross-entropy gradient to each hidden state.
    return h, labels, w


def gradients(head, h, labels, weights, total):
    grads = []
    measurements = []
    for i in range(0, len(labels), 64):
        cut = slice(i, i + 64)
        x = h[cut].detach().requires_grad_()
        y = labels[cut]
        z = learner.logits(head, x).float()
        losses = F.cross_entropy(z, y, reduction="none")
        cost = (losses.double() * weights[cut]).sum()
        (dx,) = torch.autograd.grad(cost / total, x)
        grads.append(dx)
        measurements.append(
            torch.stack(
                [
                    cost.detach(),
                    losses.detach().double().sum(),
                    (z.detach().argmax(-1) == y).double().sum(),
                ]
            )
        )
    return torch.cat(grads), torch.stack(measurements).sum(0)


def update(net, cache, batch, u, op, k):
    op.zero_grad(set_to_none=True)
    lr = rate(k)
    op.param_groups[0]["lr"] = lr
    info = []
    head = learner.classifier(net)
    with u.apply_to(net.model):
        for r in parts(batch):
            h, y, w = piece(net, cache, r)
            dx, scores = gradients(head, h, y, w, len(batch))
            h.backward(dx)
            info.append(scores)
            del h, dx
    assert all(p.grad is not None for p in u.parameters())
    norm = torch.nn.utils.clip_grad_norm_(u.parameters(), 1.0, error_if_nonfinite=True)
    op.step()
    loss, nll, correct = torch.stack(info).sum(0).tolist()
    report = dict(
        step=k,
        loss=loss / len(batch),
        nll=nll,
        correct=int(correct),
        sites=sum(len(r["target"]) for r in batch),
        count=len(batch),
        norm=norm.item(),
        rate=lr,
    )
    if not all(math.isfinite(x) for x in report.values()):
        raise ArithmeticError(report)
    return report


def reader(net, spec):
    from safetensors.torch import load_file

    x = load_file(c.check(s.WEIGHTS, spec["weights"]))
    assert learn.digest(x) == spec["terminal"]
    u = network.Update(net.model, rank=s.RANK)
    u.load_state_dict(x, strict=True)
    assert sum(p.numel() for p in u.parameters()) == spec["trainable"]
    return u.requires_grad_(False).eval().to(net.device)
