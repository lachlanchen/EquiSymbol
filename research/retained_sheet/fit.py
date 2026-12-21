"""Train one estimator to reproduce the projected response of a document."""

from __future__ import annotations

from time import perf_counter
import math
import sys
import numpy as np
import torch
from safetensors.torch import save

from equisymbol.visual_dialogue import site_estimator as policy
from . import record, study as s
from .study import c, d

BATCH = 8
EPOCHS = 6
WARM = 58
PEAK = 0.0007
STEPS = s.N // BATCH * EPOCHS
HISTORY = s.A / "learning.jsonl.gz"


def rate(t):
    if not 1 <= t <= STEPS:
        raise ValueError("Invalid optimizer step")
    if t <= WARM:
        return PEAK * t / WARM
    return PEAK * 0.5 * (1 + math.cos(math.pi * (t - WARM) / (STEPS - WARM)))


def schedule():
    rng = np.random.default_rng(s.SEED)
    for epoch in range(EPOCHS):
        order = rng.permutation(s.N).tolist()
        for i in range(0, len(order), BATCH):
            yield epoch, order[i : i + BATCH]


def learn(model, optimizer, device, batch, t):
    lr = rate(t)
    optimizer.param_groups[0]["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    loss = 0
    for x, hw, m in batch:
        f = model.objective(x.to(device), hw, m.to(device))
        loss = loss + f.detach()
        (f / len(batch)).backward()
    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return dict(t=t, loss=float(loss) / len(batch), grad=float(grad), lr=lr)


def fetch(records, order):
    batch = []
    for i in order:
        rec = records[i]
        if i != rec["ordinal"]:
            raise ValueError("Unaligned training sample")
        x, t = record.features(record.address(i), rec["sha256"], rec["grid"])
        batch.append((x, tuple(rec["grid"]), t))
    return batch


def main(pin):
    stage = "fit"
    tick = s.start(stage, True)
    meta, files = s.load("teacher", pin)
    files |= s.code("fit")
    assert meta["summary"]["documents"] == s.N
    records = list(c.consume(record.LEDGER, meta["ledger"]))
    assert record.aggregate(records) == meta["summary"]
    assert [r["ordinal"] for r in records] == list(range(s.N))
    if s.STATE.exists() or HISTORY.exists():
        raise FileExistsError("Existing learning release")
    log = []
    gpu = {}
    with d.device(gpu) as device:
        torch.manual_seed(s.SEED)
        model = policy.Estimator().train().to(device)
        optim = torch.optim.AdamW(
            model.parameters(),
            lr=PEAK,
            weight_decay=0.01,
            betas=(0.9, 0.999),
            eps=1.0e-8,
        )
        params = sum(p.numel() for p in model.parameters())
        begin = d.NOW()
        for t, (epoch, order) in enumerate(schedule(), 1):
            start = perf_counter()
            batch = fetch(records, order)
            got = perf_counter()
            step = learn(model, optim, device, batch, t)
            elapsed = perf_counter() - got
            entry = step | dict(
                epoch=epoch, order=order, fetch_s=got - start, learn_s=elapsed
            )
            if not math.isfinite(entry["loss"]):
                raise ArithmeticError("Non-finite objective")
            log.append(entry)
            del batch
            if t % 48 == 0:
                print(
                    "step",
                    t,
                    "of",
                    STEPS,
                    "loss",
                    round(step["loss"], 6),
                    "seconds",
                    round(got - begin, 2),
                    flush=True,
                )
        wall = d.NOW() - begin
        assert STEPS == s.STEPS == len(log)
        model.eval().requires_grad_(False)
        blob = save({k: v.cpu().contiguous() for k, v in model.state_dict().items()})
        sha = c.install(s.STATE, lambda stream: stream.write(blob))
        fresh = policy.load(s.STATE, sha, device)
        for x, shape, _ in fetch(records, [0, s.N - 1]):
            assert np.array_equal(
                fresh.estimate(x.to(device), shape), model.estimate(x.to(device), shape)
            )
    updates = c.rows(HISTORY, log)
    by_epoch = []
    for e in range(EPOCHS):
        rows = [r for r in log if r["epoch"] == e]
        assert sorted(i for r in rows for i in r["order"]) == list(range(s.N))
        by_epoch.append(
            dict(
                epoch=e,
                loss=sum(x["loss"] for x in rows) / len(rows),
                clipped=sum(x["grad"] > 1 for x in rows),
                load_s=sum(x["fetch_s"] for x in rows),
                training_s=sum(x["learn_s"] for x in rows),
            )
        )
    s.publish(
        stage,
        tick,
        files | c.pins([s.STATE, HISTORY]),
        selection=meta["selection"],
        teacher=pin,
        updates=updates,
        weights=sha,
        bytes=len(blob),
        steps=STEPS,
        trainable=params,
        epochs=by_epoch,
        batch=BATCH,
        elapsed=wall,
        sites=EPOCHS * meta["summary"]["sites"],
        gpu=gpu,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
