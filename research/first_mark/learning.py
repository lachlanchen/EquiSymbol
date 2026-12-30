"""Fit only the additional language matrices. All targets are sequences of marks."""

import math
import random
from statistics import mean

import torch
from torch.nn import functional as F
from equisymbol import first_mark as m, strip_author as pen
from . import study as s

EPOCHS = 2
TOKENS = 4096
BATCH = 16
LR = 0.00012
DECAY = 0.01
CLIP = 1.0


def deps():
    return [
        s.path("course"),
        s.R / "course.py",
        s.R / "learning.py",
        s.R / "train.py",
        s.R / "preflight.py",
        s.A / "schedule.md",
        "tests/test_strip_learning.py",
    ]


def curriculum(pin):
    course = s.read("course", pin)
    _, book = s.curves()
    rows = list(s.records(course, s.COURSE))
    assert (
        book.digest == course["alphabet"]
        and len(rows) == s.TRAIN
        and course["verified"]
    )
    for i, r in enumerate(rows):
        assert i == r["i"] and r["prompt"] and r["answer"][-1] == m.END
        assert len(r["answer"]) > 1 and m.END not in r["answer"][:-1]
    return book, rows


def length(r):
    return len(r["prompt"]) + len(r["answer"]) - 1


def plan(rows):
    orders = []
    for ep in range(EPOCHS):
        rng = random.Random(s.SEED + ep)
        ids = list(range(len(rows)))
        rng.shuffle(ids)
        batches = []
        for offset in range(0, len(ids), 256):
            pool = sorted(
                ids[offset : offset + 256], key=lambda k: (-length(rows[k]), k)
            )
            chunk = []
            for i in pool:
                if chunk and (
                    len(chunk) >= BATCH
                    or (len(chunk) + 1) * length(rows[chunk[0]]) > TOKENS
                ):
                    batches.append(chunk)
                    chunk = []
                chunk.append(i)
            if chunk:
                batches.append(chunk)
        rng.shuffle(batches)
        assert sorted(i for b in batches for i in b) == list(range(len(rows)))
        assert all(
            len(g) <= BATCH and max(length(rows[i]) for i in g) * len(g) <= TOKENS
            for g in batches
        )
        orders += batches
    return orders


def packet(rows, book, device):
    xs = []
    pos = []
    labels = []
    width = max(map(length, rows))
    bounds = []
    for j, r in enumerate(rows):
        q, y = list(r["prompt"]), list(r["answer"])
        xs.append(q + y[:-1] + [m.PAD] * (width - length(r)))
        a = len(q) - 1
        pos += list(range(j * width + a, j * width + a + len(y)))
        labels.extend(book.index[i] for i in y)
        bounds.append(len(y))
    return tuple(
        torch.tensor(v, dtype=torch.long, device=device) for v in (xs, pos, labels)
    ), bounds


def prediction(trunk, ids, batch):
    # Strict causality makes righthand padding invisible at all paid positions.
    tokens, idx, labels = batch
    lm = trunk.language_model
    hidden = lm(input_ids=tokens, use_cache=False, return_dict=True).last_hidden_state
    paid = hidden.flatten(0, 1).index_select(0, idx)
    logits = F.linear(paid, lm.embed_tokens.weight).index_select(1, ids)
    return F.cross_entropy(logits.float(), labels, reduction="none"), logits


def rate(i, n):
    warm = max(1, math.ceil(0.06 * n))
    progress = max(0.0, (i + 1 - warm) / max(1, n - warm))
    return LR * min(1.0, (i + 1) / warm) * (0.55 + 0.45 * math.cos(math.pi * progress))


def setup():
    trunk, delta, info = pen.language("cuda:0", seed=s.SEED)
    assert not any(p.requires_grad for p in trunk.parameters())
    assert all(p.requires_grad and p.dtype == torch.float32 for p in delta.parameters())
    optim = torch.optim.AdamW(
        delta.parameters(),
        lr=LR,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=DECAY,
        fused=True,
    )
    return trunk, delta.train(), info, optim


def step(trunk, delta, opt, book, ids, items, i, n, check=False):
    batch, _ = packet(items, book, ids.device)
    opt.zero_grad(set_to_none=True)
    alpha = rate(i, n)
    for g in opt.param_groups:
        g["lr"] = alpha
    loss, _ = prediction(trunk, ids, batch)
    mean_loss = loss.mean()
    mean_loss.backward()
    if check:
        assert all(p.grad is not None for p in delta.parameters())
        assert not any(p.grad is not None for p in trunk.parameters())
    norm = torch.nn.utils.clip_grad_norm_(
        delta.parameters(), CLIP, error_if_nonfinite=True
    )
    opt.step()
    if check:
        assert all(torch.isfinite(p).all() for p in delta.parameters())
    x, y = mean_loss.detach().item(), norm.item()
    assert math.isfinite(x) and math.isfinite(y) and x >= 0
    return dict(
        step=i + 1,
        lr=alpha,
        norm=y,
        nats=x,
        paid=len(loss),
        padded=batch[0].numel(),
        real=sum(map(length, items)),
        rows=[r["i"] for r in items],
    )


def digest(delta):
    from hashlib import sha256

    h = sha256()
    for k, v in sorted(delta.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def summary(updates):
    paid = sum(r["paid"] for r in updates)
    return dict(
        steps=len(updates),
        examples=sum(len(r["rows"]) for r in updates),
        padded=sum(r["padded"] for r in updates),
        real=sum(r["real"] for r in updates),
        target=paid,
        max_padded=max(r["padded"] for r in updates),
        mean_step_loss=mean(r["nats"] for r in updates),
        mean_target_loss=sum(r["nats"] * r["paid"] for r in updates) / paid,
        max_norm=max(r["norm"] for r in updates),
        clipped=sum(r["norm"] > CLIP for r in updates),
    )
