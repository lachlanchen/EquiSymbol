"""Learn comparable action scores in the common visual field."""

from __future__ import annotations
import math
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import save
import torch
from torch.nn import functional as F

from equisymbol.visual_dialogue import accepted_ink as m
from research.reading_field import study as gpu
from . import targets, observe, study as s
from .study import c

BATCH = 64
SEED = 1200462
PASSES = 12
RATES = (0.001, 0.00005)
WARM = 150


def objective(name, z, hits, valid):
    h = hits.to(z.dtype)
    if name == "binary":
        terms = F.binary_cross_entropy_with_logits(z, h, reduction="none")
        return (terms * valid).sum(-1)
    if name not in ("reference", "normalised"):
        raise ValueError(name)
    # An action with logit zero always receives target weight one half.
    ref = z.new_zeros(len(z), 1)
    logsum = torch.logsumexp(
        torch.cat([ref, z.masked_fill(~valid, -torch.inf)], 1), dim=1
    )
    mass = 0.5 + h.sum(1)
    loss = mass * logsum - (z * h).sum(1)
    return loss if name == "reference" else loss / mass


def rate(step, total):
    if step <= WARM:
        return RATES[0] * step / WARM
    angle = math.pi * (step - WARM) / (total - WARM)
    return RATES[1] + 0.5 * (RATES[0] - RATES[1]) * (1 + math.cos(angle))


def order(n):
    state = np.random.Generator(np.random.PCG64(SEED + 1))
    return np.stack([state.permutation(n) for _ in range(PASSES)]).astype("<i8")


def dump(model):
    values = {k: t.detach().contiguous().cpu() for k, t in model.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise ArithmeticError("Nonfinite weights")
    return save(values)


def train(name, x, y, schedule):
    start = perf_counter()
    torch.manual_seed(SEED)
    net = m.Head()
    initial = c.digest(dump(net))
    net = net.to(x.device, memory_format=torch.channels_last).train()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=RATES[0], betas=(0.9, 0.98), weight_decay=0.01, eps=1e-8
    )
    n = len(x)
    total = len(schedule) * math.ceil(n / BATCH)
    step = 0
    curves = []
    for epoch, ids in enumerate(schedule, 1):
        ledger = []
        for codes in ids.split(BATCH):
            step += 1
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = rate(step, total)
            observations = x.index_select(0, codes)
            targets = y.index_select(0, codes)
            valid = observations[..., 0].reshape(len(codes), -1) > 0
            z = net(observations)
            losses = objective(name, z, targets, valid)
            loss = losses.mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            with torch.no_grad():
                best, j = z.masked_fill(~valid, -torch.inf).max(dim=1)
                hits = targets.gather(1, j[:, None]).flatten()
                offered = best > 0
                ledger.append(
                    torch.stack(
                        [
                            losses.detach().sum(),
                            hits.sum(),
                            offered.sum(),
                            (hits * offered).sum(),
                            norm,
                        ]
                    )
                )
        updates = torch.stack(ledger).double().cpu().numpy()
        if not np.isfinite(updates).all():
            raise ArithmeticError("Nonfinite epoch")
        cost, hit, offered, positive, _ = updates.sum(0).tolist()
        curves.append(
            dict(
                epoch=epoch,
                steps=step,
                online_mean=cost / n,
                hits=int(hit),
                offers=int(offered),
                true_offers=int(positive),
                max_gradient=float(updates[:, -1].max()),
            )
        )
        print(name, epoch, step, round(cost / n, 6), int(hit), flush=True)
    assert total == step
    raw = dump(net)
    return raw, dict(
        steps=step,
        epochs=curves,
        initializer=initial,
        seconds=perf_counter() - start,
        weights=c.digest(raw),
        bytes=len(raw),
        exposures=n * len(schedule),
    )


def matrix(path, sha, dtype, shape, device):
    p = c.check(path, sha)
    assert p.stat().st_size == int(np.prod(shape)) * np.dtype(dtype).itemsize
    x = np.memmap(p, dtype=dtype, mode="c", shape=shape)
    v = torch.as_tensor(x)
    out = torch.empty_like(v, device=device)
    for i in range(0, len(v), 128):
        out[i : i + 128].copy_(v[i : i + 128])
    return out


def asset(name):
    if name not in m.NAMES:
        raise KeyError(name)
    return m.ROOT / (name + ".safetensors")


def fitted(pin):
    meta, h = s.read("fit", pin)
    n = observe.COUNT
    assert (
        meta["questions"] == n
        and meta["parameters"] == m.COUNT
        and not meta["test_references"]
    )
    assert meta["order"] == c.digest(order(n).tobytes()) and sorted(
        meta["arms"]
    ) == sorted(m.NAMES)
    assert len({e["initializer"] for e in meta["arms"].values()}) == 1
    for k, v in meta["arms"].items():
        assert (
            v["steps"] == math.ceil(n / BATCH) * PASSES and v["exposures"] == n * PASSES
        )
        assert c.check(asset(k), v["weights"]).stat().st_size == v["bytes"]
    return meta, h | {str(asset(k)): meta["arms"][k]["weights"] for k in m.NAMES}


def main(pin):
    start = s.begin("fit")
    doc, h = s.read("targets", pin)
    n = doc["counts"]["questions"]
    assert not doc["test_references"] and n == observe.COUNT
    if any(asset(k).exists() for k in m.NAMES):
        raise FileExistsError("Fit archive already present")
    schedule = order(n)
    arms = {}
    states = {}
    perf = {}
    with gpu.device(perf) as device:
        x = matrix(
            targets.X, doc["inputs"], "<f2", (n, m.GRID, m.GRID, m.CHANNELS), device
        )
        y = matrix(targets.Y, doc["labels"], "u1", (n, m.SITES), device)
        assert (
            int(y.sum().item()) == doc["counts"]["accept"] and int(y.max().item()) <= 1
        )
        sample = torch.as_tensor(schedule, device=device)
        for name in m.NAMES:
            states[name], arms[name] = train(name, x, y, sample)
    assert len({v["initializer"] for v in arms.values()}) == 1
    for name, raw in states.items():
        hraw = c.install(asset(name), lambda out: out.write(raw))
        assert hraw == arms[name]["weights"]
        asset(name).chmod(0o644)
        m.load(asset(name), hraw)
    bind = h | s.bind(s.R / "fit.py")
    s.publish(
        "fit",
        start,
        bind,
        targets=pin,
        gpu=perf,
        arms=arms,
        questions=n,
        batch=BATCH,
        seed=SEED,
        passes=PASSES,
        order=c.digest(schedule.tobytes()),
        parameters=m.COUNT,
        combined=m.COUNT + 16080202,
        test_references=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
