"""Run only the matched one-pass fits. No validation request enters training."""

from collections import Counter
import math
import sys
from safetensors.torch import load_file, save
import torch

from research.visual_dialogue import blocks, common as c, fit as control, learn, prepare
from research.reading_field import study as d
from . import bank, learner as l, study as s


def trained(arm):
    if arm not in s.TRAINED:
        raise ValueError("Not a fitted arm")
    return s.WEIGHTS / (arm + ".safetensors")


def summarize(rows):
    levels = ("one", "two", "four", "complete")
    n = sum(r["labels"] for r in rows)
    return dict(
        steps=len(rows),
        sites=n,
        clipped=sum(r["norm"] > 1 for r in rows),
        mean_step_ce=math.fsum(r["ce"] for r in rows) / len(rows),
        mean_site_nats=math.fsum(r["nats"] for r in rows) / n,
        correct=sum(int(r["correct"]) for r in rows),
        sufficient=sum(int(r["certified"]) for r in rows),
        mean_target_mass=math.fsum(r["mass"] for r in rows) / n,
        distances={k: math.fsum(r[k] for r in rows) / len(rows) for k in levels},
    )


def audit(rows, seq, data, arm):
    control.audit(rows, seq, data)
    for r in rows:
        if not (
            0 <= r["certified"] <= r["correct"] <= r["labels"]
            and r["contradicted"] == 0
        ):
            raise ArithmeticError("Invalid counts")
        p = (0.0, r["one"], r["two"], r["four"], r["complete"], 1.0)
        if any(a > b + 1e-10 for a, b in zip(p, p[1:])):
            raise ArithmeticError("Invalid order of resolution")
        if arm == "answer":
            assert r["mass"] == r["complete"] == r["certified"] == 0
        else:
            assert 0.6 * r["labels"] - 1e-9 <= r["mass"] <= r["labels"] + 1e-9


def run(net, cache, levels, spec, checkpoint, stamp, clock):
    gpu = net.lm_head.weight.device
    turns = cache.turns
    seq, stats = l.order(turns)
    assert spec["order"] == stats
    delta, op = learn.initialization(net.model)
    assert learn.digest(delta.state_dict()) == spec["initial"]
    count = sum(p.numel() for p in delta.parameters())
    assert count == spec["parameters"]
    resident = l.suffix_only(net)
    if checkpoint.exists():
        rows, attempts = control.restore(delta, op, checkpoint, stamp)
    else:
        rows, attempts = [], []
    start = len(rows)
    attempts.append(dict(resumed=start, cost=None))
    t = d.NOW()
    for i, event in zip(range(0, len(seq), blocks.STRIDE), spec["blocks"], strict=True):
        if i < start:
            continue
        path = bank.CACHE / blocks.file(i)
        steps = seq[i : i + blocks.STRIDE]
        with blocks.reader(path, event["block"], i, steps) as f:
            for j, split in enumerate(steps, i):
                stream = (
                    bank.load(f, turns, j, b, g, gpu) for b, g in enumerate(split)
                )
                row = l.step(net, delta, op, stream, levels, j + 1)
                rows.append(row)
                if j == 0 or len(rows) % 32 == 0:
                    print(
                        "update",
                        j + 1,
                        "ce",
                        round(row["ce"], 4),
                        "dist",
                        round(row["complete"], 4),
                        "wall",
                        round(d.NOW() - t, 2),
                        "peak_MiB",
                        torch.cuda.max_memory_allocated() >> 20,
                        flush=True,
                    )
        if len(rows) % control.BEAT == 0:
            attempts[-1]["cost"] = c.cost(clock)
            control.checkpoint(delta, op, rows, attempts, checkpoint, stamp)
    elapsed = d.NOW() - t
    assert not any(p.requires_grad or p.grad is not None for p in net.parameters())
    assert not delta.in_use
    state = {k: v.detach().cpu().contiguous() for k, v in delta.state_dict().items()}
    if any(
        v.dtype != torch.float32 or not torch.isfinite(v).all() for v in state.values()
    ):
        raise ArithmeticError("Damaged parameters")
    assert learn.digest(state) != spec["initial"]
    return state, rows, attempts, elapsed, resident


def main(arm, prefix):
    name = "fit-" + arm
    start = s.begin(name, cuda=True)
    weights = trained(arm)
    ledger = s.A / f"{name}.jsonl.gz"
    bank.private()
    checkpoint = bank.CACHE / (arm + ".resume")
    for p in (weights, ledger):
        if p.exists():
            raise FileExistsError(p)
    spec = s.read("prefix", prefix)
    trial = s.read("preflight", spec["preflight"])
    bound = spec["bindings"] | {str(s.path("prefix")): prefix}
    stamp = c.digest(c.orjson.dumps([arm, bound], option=c.orjson.OPT_SORT_KEYS))
    gpu = {}
    with prepare.Planes("fit", s.FIT) as cache:
        bytask = Counter(r["task"] for r in cache.turns)
        with d.restore(s.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            levels = l.hierarchy(arm, net.lm_head.weight.device)
            grouping = l.describe(levels)
            assert grouping == trial["groups"][arm]
            state, rows, attempts, elapsed, resident = run(
                net, cache, levels, spec, checkpoint, stamp, start
            )
        audit(rows, learn.plan(cache.turns), cache.turns, arm)
    trace = c.rows(ledger, rows)
    sha = c.install(weights, lambda stream: stream.write(save(state)))
    terminal = learn.digest(state)
    assert learn.digest(load_file(weights)) == terminal
    s.publish(
        name,
        start,
        bound,
        arm=arm,
        prefix=prefix,
        groups=grouping,
        order=spec["order"],
        trainable=spec["parameters"],
        resident_frozen=resident,
        initial=spec["initial"],
        terminal=terminal,
        weights=sha,
        bytes=weights.stat().st_size,
        ledger=trace,
        progress=attempts,
        gpu=gpu,
        training_s=elapsed,
        stamp=stamp,
        tasks=bytask,
        totals=summarize(rows),
        intervals=[summarize(rows[i : i + 128]) for i in range(0, len(rows), 128)],
    )
    if checkpoint.exists() and c.check(weights, sha) and c.check(ledger, trace):
        checkpoint.unlink()


if __name__ == "__main__":
    main(*sys.argv[1:])
