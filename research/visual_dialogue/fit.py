"""Matched answer-only and signed prediction updates of the visual generator."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
import math
import os
import sys

import torch
from safetensors.torch import load_file, save

from . import blocks, common as c, learn, device, features, prepare

CODE = c.R / "fit.py"
BEAT = 128


def files(arm):
    if arm not in c.ARMS[1:]:
        raise ValueError("Invalid update")
    return (
        c.E / f"{arm}.json",
        c.E / f"{arm}.jsonl.gz",
        c.W / f"{arm}.safetensors",
        c.W / f"{arm}.continuation",
    )


def restore(net, op, path, stamp):
    # Only for an interrupted process, never for a different run or model.
    x = torch.load(path, map_location="cpu", weights_only=True)
    if (
        x["stamp"] != stamp
        or not 0 < len(x["steps"]) <= learn.STEPS
        or len(x["steps"]) % BEAT
    ):
        raise ValueError("Invalid recovery handoff")
    net.load_state_dict(x["model"], strict=True)
    op.load_state_dict(x["op"])
    assert x["sha256"] == learn.digest(net.state_dict())
    assert all(r["step"] == i + 1 for i, r in enumerate(x["steps"]))
    return x["steps"], x["attempts"]


def checkpoint(net, op, steps, attempts, path, stamp):
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            torch.save(
                dict(
                    stamp=stamp,
                    model=net.state_dict(),
                    op=op.state_dict(),
                    steps=steps,
                    attempts=attempts,
                    sha256=learn.digest(net.state_dict()),
                ),
                out,
            )
            out.flush()
            os.fsync(out.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def regroup(rows):
    epochs = []
    for i in range(0, len(rows), BEAT):
        block = rows[i : i + BEAT]
        n = sum(r["labels"] for r in block)
        epochs.append(
            dict(
                first=i + 1,
                last=i + len(block),
                labels=n,
                nats_per_position=math.fsum(
                    r["token_nats"] * r["labels"] for r in block
                )
                / n,
                clipped=sum(r["norm"] > 1 for r in block),
                **{
                    k: math.fsum(r[k] for r in block) / len(block)
                    for k in ("ce", "contrast", "signal", "lr", "norm")
                },
            )
        )
    return epochs


def audit(rows, seq, turns=None):
    if len(rows) != learn.STEPS or len(rows) != len(seq):
        raise ValueError("Incomplete comparison")
    for t, (r, groups) in enumerate(zip(rows, seq, strict=True), 1):
        if (
            r["step"] != t
            or r["lr"] != learn.rate(t)
            or r["norm"] < 0
            or not all(math.isfinite(v) for v in r.values())
        ):
            raise ValueError("Damaged update")
        if turns is not None:
            assert r["labels"] == sum(
                len(turns[i]["y"]) for group in groups for i in group
            )


def perform(arm, trunk, order, turns, spec, recs, progress, stamp, clock):
    net, op = learn.initialization(trunk)
    assert learn.digest(net.state_dict()) == spec["initial"]
    if progress.exists():
        rows, attempts = restore(net, op, progress, stamp)
    else:
        rows, attempts = [], []
    start = len(rows)
    attempts.append({"resumed": start, "cost": None})
    tick = device.tick()
    for k, rec in enumerate(recs):
        for t in range(rec["first"], rec["last"] + 1, blocks.STRIDE):
            if t < start:
                continue
            name = blocks.file(t)
            steps = order[t : t + blocks.STRIDE]
            with blocks.reader(
                features.root(k) / name, rec["files"][name], t, steps
            ) as fd:
                for i, groups in enumerate(steps, t):
                    assert i == len(rows)
                    stream = (
                        blocks.fetch(fd, turns, i, j, g, trunk.device, 2048)
                        for j, g in enumerate(groups)
                    )
                    row = learn.update(trunk, net, op, stream, arm, i + 1)
                    assert row["labels"] == sum(
                        len(turns[v]["y"]) for g in groups for v in g
                    )
                    rows.append(row)
                    if len(rows) % 16 == 0 or i < 2:
                        print(
                            "train",
                            arm,
                            i + 1,
                            round(row["ce"], 5),
                            round(row["contrast"], 5),
                            round(row["norm"], 5),
                            round(row["lr"], 9),
                            torch.cuda.max_memory_allocated(),
                            round(device.tick() - tick, 3),
                            flush=True,
                        )
            if len(rows) % BEAT == 0:
                attempts[-1]["cost"] = c.cost(clock)
                checkpoint(net, op, rows, attempts, progress, stamp)
    elapsed = device.tick() - tick
    audit(rows, order, turns)
    assert not any(p.requires_grad or p.grad is not None for p in trunk.parameters())
    assert not net.in_use
    state = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
    assert all(
        t.dtype == torch.float32 and torch.isfinite(t).all() for t in state.values()
    )
    assert (
        learn.digest(state) != spec["initial"]
        and sum(v.numel() for v in state.values()) == spec["parameters"]
    )
    return state, rows, attempts, elapsed


def fit(arm, pin):
    clock = c.start()
    result, ledger, weights, progress = files(arm)
    for f in (result, ledger, weights):
        if f.exists():
            raise FileExistsError(f)
    source = c.closed("prefix.json", pin)
    spec, recs, total = features.parts(source["trial"], source["parts"])
    assert source["counts"] == total
    bindings = {**source["bindings"], str(c.E / "prefix.json"): pin, **c.pins((CODE,))}
    stamp = c.digest(c.orjson.dumps([arm, bindings], option=c.orjson.OPT_SORT_KEYS))
    gpu = {}
    with prepare.Planes("fit", spec["planes"]) as cache:
        order, stats = features.order(cache.turns)
        assert stats == source["order"] == spec["order"]
        bytask = Counter(t["task"] for t in cache.turns)
        with device.open_reader(gpu) as trunk:
            state, rows, attempts, elapsed = perform(
                arm, trunk, order, cache.turns, spec, recs, progress, stamp, clock
            )
    assert (
        gpu["base"] == spec["gpu"]["base"]
        and sum(r["labels"] for r in rows) == total["labels"]
    )
    c.verify(bindings)
    steps = c.rows(ledger, rows)
    loaded = list(c.consume(ledger, steps))
    audit(loaded, order)
    assert rows == loaded
    raw = save(dict(sorted(state.items())))
    final = c.install(weights, lambda stream: stream.write(raw))
    fresh = load_file(c.check(weights, final))
    identity = learn.digest(fresh)
    assert identity == learn.digest(state)
    record = dict(
        bindings=bindings,
        arm=arm,
        stamp=stamp,
        coefficient=learn.COEFFICIENT if arm == "predict" else 0.0,
        prefix=pin,
        initial=spec["initial"],
        parameters=spec["parameters"],
        order=stats,
        tasks=bytask,
        counts=total,
        training_s=elapsed,
        ledger=steps,
        attempts=attempts,
        trace=regroup(rows),
        weights=final,
        weight_bytes=len(raw),
        terminal=identity,
        gpu=gpu,
        cost=c.cost(clock),
    )
    print("complete", arm, final, c.save(result, record), flush=True)
    progress.unlink(missing_ok=True)


def check_arm(arm, pin, prefix=None):
    result, ledger, weights, _ = files(arm)
    rec = c.closed(result.name, pin)
    assert rec["arm"] == arm and rec["initial"] != rec["terminal"]
    if prefix is not None and rec["prefix"] != prefix:
        raise ValueError("Different visual data")
    rows = list(c.consume(ledger, rec["ledger"]))
    audit(rows, range(learn.STEPS))
    assert (
        rec["trace"] == regroup(rows)
        and sum(r["labels"] for r in rows) == rec["counts"]["labels"]
    )
    assert rec["coefficient"] == (learn.COEFFICIENT if arm == "predict" else 0.0)
    state = load_file(c.check(weights, rec["weights"]))
    assert all(torch.isfinite(v).all() for v in state.values())
    assert rec["terminal"] == learn.digest(state)
    return rec


if __name__ == "__main__":
    fit(*sys.argv[1:])
