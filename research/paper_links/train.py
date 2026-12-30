"""Use the original visual training table and the matching model's exact update geometry."""

from time import perf_counter
from hashlib import sha256
import sys
import numpy as np
import torch
from safetensors.torch import save
from equisymbol import paper_interaction as link
from equisymbol.paper_routes import objective
from research.scientific_reading import train as old, study as sc, prepare
from . import study as s
from .study import c
from research.scientific_reading.train import EPOCHS, BATCH, LR, SEED, schedule

RESERVATION = "c829c7a7db3a1c42039d491143a04d06c1409380f62646e44cc9934157605f22"
PARENT = "1ab1ac0474004d532ccc51ecd1764d1c0b05350ae6d5c312c99d2be7bfe46f03"
PREPARE = "fee34c346753a698c91bc7c382c43a65c34c4ad6a3ac5d73246a2c2042415c2d"
MODEL = "equisymbol/paper_interaction.py"
WEIGHTS = "link.safetensors"


def checks():
    return [
        *prepare.bindings(),
        sc.R / "study.py",
        MODEL,
        s.R / "train.py",
        c.check(sc.path("match"), PARENT),
        c.check(sc.path("prepare"), PREPARE),
        c.check(s.path("reserve"), RESERVATION),
    ]


def fit(table):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    net = link.Interaction().to(table.device)
    initial = c.digest(save(net.state_dict()))
    local = c.digest(save(net.local.state_dict()))
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=LR,
        weight_decay=0.01,
        betas=(0.9, 0.98),
        eps=1.0e-8,
        fused=table.device == "cuda",
    )
    plan = [table.order(i) for i in range(EPOCHS)]
    total = sum(map(len, plan))
    blocks = sha256()
    step = 0
    curve = []
    sync = torch.cuda.synchronize if table.device == "cuda" else lambda: None
    sync()
    start = perf_counter()
    for epoch, order in enumerate(plan):
        count = 0
        metrics = torch.zeros(4, device=table.device)
        for ids in order:
            opt.param_groups[0]["lr"] = schedule(step, total)
            blocks.update(len(ids).to_bytes(4, "little") + ids.astype("<i4").tobytes())
            batch = table.take(ids)
            opt.zero_grad(set_to_none=True)
            loss, row = objective(net, *batch[:-1], target=batch[-2])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            metrics[:3] += row
            metrics[3] = torch.maximum(norm.detach(), metrics[3])
            opt.step()
            step += 1
            count += len(ids)
        assert count == table.n and torch.isfinite(metrics).all()
        values = metrics.cpu().tolist()
        record = dict(
            epoch=epoch + 1,
            n=count,
            loss=values[0] / count,
            alignment=values[1] / count,
            first=values[2] / count,
            max_norm=values[3],
            seconds=perf_counter() - start,
        )
        curve.append(record)
        print(
            epoch + 1,
            round(record["loss"], 5),
            round(record["first"], 4),
            round(record["seconds"], 3),
            flush=True,
        )
    sync()
    wall = perf_counter() - start
    assert (
        step == total
        and wall > 0
        and all(torch.isfinite(v).all() for v in net.parameters())
    )
    return net, dict(
        parameters=sum(v.numel() for v in net.parameters()),
        baseline=local,
        initial=initial,
        visits=table.n * EPOCHS,
        epochs=EPOCHS,
        updates=total,
        batch=BATCH,
        order=blocks.hexdigest(),
        curve=curve,
        training_seconds=wall,
    )


def main(reserve):
    assert reserve == RESERVATION
    t, b = s.begin("train", *checks(), gpu=True)
    s.read("reserve", reserve)
    prepared = sc.read("prepare", PREPARE)
    baseline = sc.read("match", PARENT)
    assert (
        baseline["prepare"] == PREPARE and baseline["verified"] and prepared["verified"]
    )
    board = s.energy.energy()
    with np.load(sc.file(prepared, prepare.TABLE), allow_pickle=False) as z:
        x = dict(z)
        prepare.validate(x)
        table = old.Table(x, "cuda")
    model, info = fit(table)
    for key in (
        "order",
        "baseline",
        "initial",
        "parameters",
        "visits",
        "epochs",
        "updates",
        "batch",
    ):
        assert baseline["fit"][key] == info[key], key
    raw = save(model.cpu().state_dict())
    digest = c.install(s.W / WEIGHTS, lambda f: f.write(raw))
    loaded = link.restore(s.W / WEIGHTS, digest)
    assert all(
        torch.equal(a, b)
        for a, b in zip(model.parameters(), loaded.parameters(), strict=True)
    )
    s.finish(
        "train",
        t,
        b,
        board=board,
        fit=info,
        bytes=len(raw),
        files={WEIGHTS: digest},
        verified=True,
        original=PARENT,
        training=PREPARE,
    )


if __name__ == "__main__":
    main(sys.argv[1])
