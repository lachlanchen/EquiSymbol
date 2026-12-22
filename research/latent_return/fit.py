"""Matched head fits with fixed visual teachers and no held observation."""

from __future__ import annotations
import math
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import save
import torch
from copy import deepcopy

from equisymbol.visual_dialogue import latent_return as m
from research.reading_field import study as gpu
from . import observe, study as s
from .study import c

BATCH = 64

SEED = m.SEED
PASSES = 18
PARAMS = 191105
EMA = 0.995


def objective(arm, z, direct, privileged, valid):
    logu = z.float().masked_fill(~valid, -1e9).log_softmax(1)
    if arm == "reverse":
        return (logu.exp() * (logu - privileged)).sum(1)
    if arm not in m.ARMS:
        raise KeyError(arm)
    target = direct if arm == "direct" else privileged.exp()
    return -(target * logu).sum(1)


def rate(step, total):
    first = total // PASSES
    if step <= first:
        return 0.0015 * step / first
    t = (step - first) / (total - first)
    return 0.000075 + 0.001425 * 0.5 * (1 + math.cos(math.pi * t))


def order(n):
    g = torch.Generator(device="cpu").manual_seed(SEED + 1)
    return (
        torch.stack([torch.randperm(n, generator=g) for _ in range(PASSES)])
        .numpy()
        .astype("<i8")
    )


def dump(model):
    values = {k: t.detach().contiguous().cpu() for k, t in model.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise ArithmeticError("Nonfinite weights")
    return save(values)


def train(name, data, schedule):
    start = perf_counter()
    torch.manual_seed(SEED)
    net = m.Head()
    initial = c.digest(dump(net))
    assert sum(p.numel() for p in net.parameters()) == PARAMS
    net = net.to(schedule.device).train()
    average = deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=0.0015,
        betas=(0.9, 0.98),
        weight_decay=0.02,
        eps=1e-8,
        fused=schedule.is_cuda,
    )
    n = len(data["local"])
    total = len(schedule) * math.ceil(n / BATCH)
    step = 0
    curves = []
    for epoch, ids in enumerate(schedule, 1):
        ledger = []
        for codes in ids.split(BATCH):
            step += 1
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = rate(step, total)

            def view(k):
                return data[k].index_select(0, codes)

            d = view("direct")
            valid = view("valid")
            p = view("other" if name == "other" else "real")
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=schedule.is_cuda
            ):
                z = net(
                    view("local"),
                    view("direction"),
                    view("scene"),
                    no_scene=name == "no_scene",
                )
            u = z + view("offset")
            losses = objective(name, u, d, p, valid)
            losses.mean().backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(average.parameters()), list(net.parameters()), 1 - EMA
                )
                j = u.masked_fill(~valid, -torch.inf).argmax(1)
                ledger.append(
                    torch.stack([losses.detach().sum(), (j == d.argmax(1)).sum(), norm])
                )
        updates = torch.stack(ledger).double().cpu().numpy()
        if not np.isfinite(updates).all():
            raise ArithmeticError("Nonfinite epoch")
        cost, hit, _ = updates.sum(0).tolist()
        curves.append(
            dict(
                epoch=epoch,
                steps=step,
                online_mean=cost / n,
                online_gaussian_cell_hits=int(hit),
                max_gradient=float(updates[:, -1].max()),
            )
        )
        print(name, epoch, step, round(cost / n, 6), int(hit), flush=True)
    assert total == step
    raw = dump(average)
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
    if name not in m.ARMS:
        raise KeyError(name)
    return m.ROOT / (name + ".safetensors")


def fitted(pin):
    meta, h = s.read("fit", pin)
    n = observe.COUNT
    assert (
        meta["questions"] == n
        and meta["parameters"] == PARAMS
        and not meta["test_references"]
    )
    assert meta["order"] == c.digest(order(n).tobytes()) and sorted(
        meta["arms"]
    ) == sorted(m.ARMS)
    assert len({e["initializer"] for e in meta["arms"].values()}) == 1
    for k, v in meta["arms"].items():
        assert (
            v["steps"] == math.ceil(n / BATCH) * PASSES and v["exposures"] == n * PASSES
        )
        assert c.check(asset(k), v["weights"]).stat().st_size == v["bytes"]
    return meta, h | {str(asset(k)): meta["arms"][k]["weights"] for k in m.ARMS}


def main(pin):
    start = s.begin("fit")
    doc, h = s.read("observe", pin)
    n = doc["questions"]
    assert not doc["test_references"] and n == observe.COUNT and doc["eye"] == 16080202
    if any(asset(k).exists() for k in m.ARMS):
        raise FileExistsError("Fit archive already present")
    schedule = order(n)
    arms = {}
    states = {}
    perf = {}
    with gpu.device(perf) as device:
        x = {
            k: matrix(observe.DATA / k, doc["files"][k], fmt, (n, *shape), device)
            for k, (fmt, shape) in observe.SHAPE.items()
        }
        assert int(x["valid"].sum()) == doc["eligible_cells"]
        sample = torch.as_tensor(schedule, device=device)
        for name in m.ARMS:
            states[name], arms[name] = train(name, x, sample)
    assert len({v["initializer"] for v in arms.values()}) == 1
    for name, raw in states.items():
        hraw = c.install(asset(name), lambda out: out.write(raw))
        assert hraw == arms[name]["weights"]
        asset(name).chmod(0o644)
        m.head(name, sha=hraw)
    bind = h | s.bind(s.R / "fit.py")
    s.publish(
        "fit",
        start,
        bind,
        observed=pin,
        gpu=perf,
        arms=arms,
        questions=n,
        batch=BATCH,
        seed=SEED,
        passes=PASSES,
        order=c.digest(schedule.tobytes()),
        ema=EMA,
        parameters=PARAMS,
        combined=PARAMS + doc["eye"] + doc["scene"],
        eye=doc["eye"],
        scene=doc["scene"],
        test_references=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
