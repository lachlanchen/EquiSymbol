"""One fixed training run for the two image encoders."""

from __future__ import annotations

from math import cos, pi
import sys

import numpy as np
from safetensors.torch import load_file, save
import torch
from torch.nn import functional as F

from research.visual_dialogue import device
from equisymbol.visual_dialogue import fovea
from . import prepare
from .prepare import c, d, model, focus

FIT = d.E / "fit.json"
UPDATES = d.E / "updates.jsonl.gz"
WEIGHTS = d.W / "order.safetensors"
BATCH = 32
EPOCHS = (32, 12)


def pins(training):
    t = c.read(prepare.TRAINING, training)
    if t["bindings"] != prepare.pins(t["method"], t["source"], t["parent"]):
        raise ValueError("Mismatched data")
    return {
        **t["bindings"],
        str(prepare.TRAINING): training,
        **c.pins([d.R / "fit.py", *device.DEVICE_CODE]),
    }


def rate(i, total, warm):
    if not 1 <= i <= total or not 0 < warm < total:
        raise ValueError("Unexpected update")
    return 0.002 * (
        i / warm
        if i <= warm
        else 0.025 + 0.4875 * (1 + cos(pi * (i - warm) / (total - warm)))
    )


def initialize(parent):
    caption = model.Caption()
    direction = model.Direction()
    state = load_file(c.check(focus.WEIGHTS, parent["weights"]))
    missing, extra = direction.load_state_dict(state, strict=False)
    assert (
        not extra
        and missing
        and all(k.startswith(("vote.", "intent.")) for k in missing)
    )
    assert all(torch.equal(direction.state_dict()[k], v) for k, v in state.items())
    return caption, direction


def update(net, op, loss, step, total, warm):
    lr = rate(step, total, warm)
    for group in op.param_groups:
        group["lr"] = lr * group.get("scale", 1.0)
    op.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True
    )
    op.step()
    return lr, norm


def optimizer(params):
    return torch.optim.AdamW(
        params, lr=0.002, betas=(0.9, 0.99), weight_decay=0.02, fused=True
    )


def row_targets(rng, orders):
    orders = np.asarray(orders)
    lengths = (orders != 0).sum(1)
    assert orders.shape[1] == 6
    assert np.array_equal(np.arange(6)[None, :] < lengths[:, None], orders > 0)
    rev = rng.integers(0, 2, len(orders), dtype=np.int64)
    inverse = np.take_along_axis(
        orders, (lengths[:, None] - 1 - np.arange(6)).clip(min=0), 1
    )
    return rev, np.where(orders > 0, inverse, 0)


def learn_rows(net, run, observations, rng):
    begin = device.tick()
    with np.load(prepare.INPUTS, allow_pickle=False) as data:
        orders = data["orders"]
        rev, backward = row_targets(rng, orders)
        tables = data["tables"]
        tiles = (
            torch.from_numpy(data["tiles"]).to(run.device, dtype=torch.float32) / 255
        )
    assert len(orders) == len(tables) == prepare.TABLES and tables.max() < len(tiles)
    assert (
        tables[np.arange(len(orders))[:, None], np.maximum(0, orders - 1)] > 0
    ).all()
    assert all(len(set(row[row > 0])) == int((row > 0).sum()) for row in orders)
    net.to(run.device, memory_format=torch.channels_last)
    op = optimizer(net.parameters())
    steps = EPOCHS[0] * len(tables) // BATCH
    i = 0
    for epoch in range(EPOCHS[0]):
        for ix in rng.permutation(len(tables)).reshape(-1, BATCH):
            i += 1
            rows = tables[ix]
            live = rows > 0
            # Empty padding never enters the encoder or batch statistics.
            actual = torch.as_tensor(rows[live], device=run.device)
            board = tiles[actual][:, None]
            n = len(board)
            moves = torch.as_tensor(rng.integers(-2, 3, (n, 2)), device=run.device)
            h, w = board.shape[2:]
            y = (
                torch.arange(h, device=run.device)[None, :, None]
                + 2
                + moves[:, 0, None, None]
            )
            x = (
                torch.arange(w, device=run.device)[None, None, :]
                + 2
                + moves[:, 1, None, None]
            )
            frame = F.pad(board, (2, 2, 2, 2))[
                torch.arange(n, device=run.device)[:, None, None], 0, y, x
            ][:, None]
            contrast = torch.as_tensor(
                rng.uniform(0.72, 1.1, (n, 1, 1, 1)),
                device=run.device,
                dtype=torch.float32,
            )
            pred = net((frame * contrast).clamp(0.0, 1.0))
            ix2 = torch.as_tensor(np.flatnonzero(live), device=run.device)
            z = (
                pred.new_zeros((rows.size, 2))
                .index_copy(0, ix2, pred)
                .reshape(BATCH, 9, 2)
            )
            side = rev[ix] ^ (epoch % 2)
            trace = torch.as_tensor(
                np.where(side[:, None], backward[ix], orders[ix]), device=run.device
            )
            loss, a, b = model.sequence_loss(
                z,
                trace,
                torch.as_tensor(side, device=run.device),
                torch.as_tensor(live, device=run.device),
            )
            lr, norm = update(net, op, loss, i, steps, steps // 8)
            obs = torch.stack((loss.detach(), a, b, norm)).tolist()
            observations.append(
                dict(
                    step=i,
                    epoch=epoch + 1,
                    part="page",
                    ids=ix.tolist(),
                    lr=lr,
                    loss=obs[0],
                    membership=obs[1],
                    order=obs[2],
                    norm=obs[3],
                )
            )
            if i % 512 == 0 or i == 1:
                print("page", i, obs, device.tick() - begin, flush=True)
    assert i == steps
    return device.tick() - begin


def learn_directions(net, run, observations, rng):
    data = focus.PhotoBatch(prepare.INPUTS)
    with np.load(prepare.INPUTS, allow_pickle=False) as f:
        label = torch.from_numpy(f["labels"]).to(run.device)
    assert len(data.planes) == len(label) == prepare.TRAIN
    net.to(run.device, memory_format=torch.channels_last)
    old, new = [], []
    for name, v in net.named_parameters():
        (new if name.startswith(("vote.", "intent.")) else old).append(v)
    assert new and old
    op = optimizer([dict(params=old, scale=0.25), dict(params=new, scale=1.0)])
    steps = EPOCHS[1] * len(label) // BATCH
    i = 0
    begin = device.tick()
    for epoch in range(EPOCHS[1]):
        for ix in rng.permutation(len(label)).reshape(-1, BATCH):
            i += 1
            x, wh, t = data.draw(ix, rng, run.device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, points, commands = net(x, wh)
            base, cell, residual = fovea.loss(logits, points, t, x.shape[-1] // 4)
            y = label[torch.as_tensor(ix, device=run.device)]
            cmd = F.cross_entropy(commands, y)
            loss = base + cmd
            lr, norm = update(net, op, loss, i, steps, 512)
            right = (commands.argmax(1) == y).sum()
            obs = torch.stack(
                (loss.detach(), cell, residual, cmd.detach(), norm, right)
            ).tolist()
            observations.append(
                dict(
                    step=i,
                    epoch=epoch + 1,
                    part="question",
                    ids=ix.tolist(),
                    lr=lr,
                    loss=obs[0],
                    cell=obs[1],
                    offset=obs[2],
                    command=obs[3],
                    norm=obs[4],
                    correct=int(obs[5]),
                )
            )
            if i % 256 == 0 or i == 1:
                print(
                    "question",
                    i,
                    [round(v, 6) for v in obs],
                    round(device.tick() - begin, 2),
                    flush=True,
                )
    assert i == steps
    return device.tick() - begin


def networks(weights, device="cpu"):
    params = load_file(c.check(WEIGHTS, weights))
    keys = set()
    models = []
    for prefix, kls in (("page.", model.Caption), ("read.", model.Direction)):
        net = kls()
        values = {
            k[len(prefix) :]: v for k, v in params.items() if k.startswith(prefix)
        }
        net.load_state_dict(values, strict=True)
        keys.update(prefix + k for k in values)
        assert all(
            torch.equal(net.state_dict()[k], v) and torch.isfinite(v).all()
            for k, v in values.items()
        )
        models.append(net.eval().requires_grad_(False).to(device))
    assert keys == set(params)
    return tuple(models)


def run(training):
    start = c.start()
    if any(x.exists() for x in (FIT, UPDATES, WEIGHTS)):
        raise FileExistsError(FIT)
    files = pins(training)
    t = prepare.checked(training)
    parent = focus.verify(t["parent"])
    torch.manual_seed(d.SEED)
    page, question = initialize(parent)
    log = []
    with device.job(0.76) as job:
        assert len(job.gpus) == 1
        initial = device.energy(job.gpus)
        elapsed = dict(
            page=learn_rows(page, job, log, np.random.default_rng(d.SEED)),
            question=learn_directions(
                question, job, log, np.random.default_rng(d.SEED)
            ),
        )
        final = device.energy(job.gpus)
        peak = torch.cuda.max_memory_allocated()
        assert peak <= 19 * (1 << 30)
        usage = dict(
            initial=initial,
            final=final,
            peak=peak,
            device=torch.cuda.get_device_name(),
            joules=device.difference(initial, final),
        )
    models = {"page": page.eval().cpu(), "read": question.eval().cpu()}
    state = {
        f"{prefix}.{name}": p.contiguous()
        for prefix, net in models.items()
        for name, p in net.state_dict().items()
    }
    assert all(torch.isfinite(x).all() for x in state.values())
    assert len(log) == (prepare.TRAIN * EPOCHS[1] + prepare.TABLES * EPOCHS[0]) // BATCH
    params = {
        prefix: sum(v.numel() for v in net.parameters())
        for prefix, net in models.items()
    }
    summary = {}
    for key in ("page", "question"):
        steps = [x for x in log if x["part"] == key]
        summary[key] = dict(
            steps=len(steps),
            exposures=BATCH * len(steps),
            first=sum(x["loss"] for x in steps[:128]) / 128,
            final=sum(x["loss"] for x in steps[-128:]) / 128,
        )
    c.verify(files)
    weights = c.install(WEIGHTS, lambda f: f.write(save(state)))
    checks = networks(weights)
    for net, restored in zip(models.values(), checks, strict=True):
        assert all(
            torch.equal(p, restored.state_dict()[n])
            for n, p in net.state_dict().items()
        )
    result = dict(
        bindings=files,
        source=t["source"],
        training=training,
        parent=t["parent"],
        alphabet=parent["alphabet"],
        weights=weights,
        bytes=WEIGHTS.stat().st_size,
        updates=c.rows(UPDATES, log),
        parameters=params,
        summary=summary,
        elapsed_s=elapsed,
        usage=usage,
        seed=d.SEED,
        torch=str(torch.__version__),
        numpy=np.__version__,
        cost=c.cost(start),
    )
    print("terminal", c.save(FIT, result), summary, params, elapsed, usage, flush=True)


def verify(pin):
    receipt = c.read(FIT, pin)
    if receipt["bindings"] != pins(receipt["training"]):
        raise ValueError("Model has changed")
    c.check(UPDATES, receipt["updates"])
    c.check(WEIGHTS, receipt["weights"])
    return receipt


if __name__ == "__main__":
    run(*sys.argv[1:])
