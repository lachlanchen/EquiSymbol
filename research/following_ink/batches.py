"""Length-aware batches, deterministically replayable from a fixed packing array."""

from math import cos, pi
import numpy as np
import torch
from . import study as s, course as c

ORDER = "teaching.i32"
GROUPS = "batches.i32"


def schedule(ix, cap, training=True):
    mask = (ix[:, c.IDENT] % 1024 != 0) == training
    keep = np.where(mask)[0].astype(np.int32)
    block = ix[keep]
    window = block[:, c.SOURCE] + block[:, c.TARGET] - 1
    tag = ((window + 7) // 8) * 256 + (block[:, c.TARGET] + 15) // 16
    rng = np.random.default_rng(s.SEED)
    idx = np.argsort(tag, kind="stable")
    splits = np.flatnonzero(np.diff(tag[idx])) + 1
    parts = []
    for ids in np.split(idx, splits):
        ids = ids.copy()
        if training:
            rng.shuffle(ids)
        span = int((window[ids].max() + 7) // 8) * 8
        unit = cap // span
        if unit < 1:
            raise ValueError("Capacity below the largest sequence")
        for j in range(0, len(ids), unit):
            pick = ids[j : j + unit]
            cols = block[pick]
            target = int(cols[:, c.TARGET].max())
            marks = int(cols[:, c.LETTERS].max())
            parts.append((keep[pick], span, target, marks))
    if training:
        rng.shuffle(parts)
    order = np.concatenate([o[0] for o in parts])
    plan = np.asarray([[len(row), x, y, z] for row, x, y, z in parts], dtype="<i4")
    assert (
        np.array_equal(np.sort(order), keep)
        and not (plan[:, 0] * plan[:, 1] > cap).any()
    )
    return order, plan


def values(ix, order, batches):
    slot = 0
    for n, width, count, letters in batches.tolist():
        rows = ix[order[slot : slot + n]]
        assert (
            len(rows) == n
            and (rows[:, c.SOURCE] + rows[:, c.TARGET] - 1 <= width).all()
        )
        assert (rows[:, c.TARGET] <= count).all() and (
            rows[:, c.LETTERS] <= letters
        ).all()
        yield rows, width, count, letters
        slot += n


def feed(data, rows, width, count, letters, device="cuda"):
    # The target j is predicted from the final run or from mark j-1. Do
    # not let an empty target or a target in the next row enter this one.
    def span(first, size, capacity):
        offsets = np.arange(capacity, dtype=np.int32)[None]
        valid = offsets < size[:, None]
        pos = offsets + first[:, None]
        pos[~valid] = 0
        result = data[pos]
        result[~valid] = 0
        return result

    origin = rows[:, c.OFFSET]
    start = rows[:, c.SOURCE]
    stop = start + rows[:, c.TARGET]
    sentence = span(origin, stop - 1, width)
    target = span(origin + start, rows[:, c.TARGET], count)
    fields = span(origin + stop, rows[:, c.LETTERS], letters)
    reveal = (start[:, None] - 1) + np.arange(count, dtype=np.int32)[None]
    reveal[target == 0] = 0
    packed = np.concatenate((sentence, fields, reveal, target), axis=1)
    return (
        torch.from_numpy(packed)
        .to(device=device, non_blocking=True)
        .split((width, letters, count, count), dim=1)
    )


def times(index, total):
    warm = max(1, round(total * 0.05))
    if index < warm:
        return (index + 1) / warm
    return 0.55 + 0.45 * cos(pi * (index + 1 - warm) / (total - warm))


LR = (0.000025, 0.00006, 0.0004)
PENALTY = 0.25


def optimizer(net):
    groups = []
    labels = []
    for key, rate in enumerate(LR):
        for matrix in (True, False):
            picked = []
            for name, param in net.named_parameters():
                index = (
                    0
                    if name.startswith("layers.") or name == "output"
                    else 1
                    if name.startswith("embedding.")
                    else 2
                )
                if key == index and (param.ndim >= 2) == matrix:
                    picked.append(param)
                    labels.append(name)
            if picked:
                groups.append(
                    dict(
                        params=picked,
                        lr=rate,
                        base=rate,
                        weight_decay=(0.01 if matrix else 0),
                    )
                )
    assert sorted(labels) == sorted(dict(net.named_parameters()))
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)


def step(net, opt, items, scale):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = group["base"] * scale
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = net(*items[:3])
        mixture, generator = prediction.nll(items[3])
        loss = mixture + PENALTY * generator
    loss.backward()
    magnitude = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, foreach=True, error_if_nonfinite=True
    )
    opt.step()
    with torch.no_grad():
        target = items[3]
        on = target.ne(0)
        g, m = prediction.masses()
        win = m.argmax(-1) + 1
        blind = g.argmax(-1) + 1
        return torch.stack(
            (
                mixture,
                generator,
                loss,
                magnitude,
                on.sum(),
                (win == target).sum(),
                (blind == target).sum(),
                (on & (win != blind)).sum(),
                (prediction.mix.sigmoid() * on).sum(),
            )
        ).float()
