"""Train one matched reader using the original, hashed 26-block cache."""

from collections import Counter
import sys

import torch
from safetensors.torch import save
from equisymbol.visual_dialogue import reading_gain as g, reading_rotation as r
from research.ink_prediction import study as old, learner as l, fit as full, bank
from research.reading_field import study as d
from research.reading_gain import optimise as o
from research.visual_dialogue import blocks, common as c, fit as control, learn, prepare
from . import study as s, trial, precision


def run(net, arm, cache, levels, spec, test, stamp, t):
    device = net.lm_head.weight.device
    delta, op = trial.fresh(arm, device)
    turns = cache.turns
    seq, stats = l.order(turns)
    assert stats == spec["order"]
    check = test["checks"][arm]
    assert (
        check["arm"] == arm
        and check["discarded"]
        and check["identity"]
        and check["restored"]
    )
    assert learn.digest(delta.state_dict()) == check["initial"]
    assert sum(p.numel() for p in delta.parameters()) == r.COUNT
    assert g.identity(g.snapshot(net.model)) == test["base"]
    checkpoint = s.W / (arm + "-optimizer.pt")
    rows, attempts = (
        control.restore(delta, op, checkpoint, stamp)
        if checkpoint.exists()
        else ([], [])
    )
    start = len(rows)
    assert start % blocks.STRIDE == 0
    attempts.append(dict(resumed=start, cost=None))
    clock = d.NOW()
    for i, event in zip(range(0, len(seq), blocks.STRIDE), spec["blocks"], strict=True):
        if i < start:
            continue
        steps = seq[i : i + blocks.STRIDE]
        with blocks.reader(bank.CACHE / blocks.file(i), event["block"], i, steps) as f:
            for j, split in enumerate(steps, i):
                stream = (
                    bank.load(f, turns, j, b, ids, device)
                    for b, ids in enumerate(split)
                )
                op.zero_grad(set_to_none=True)
                values = o.credit(
                    net, delta.apply_to(net.model, accumulate=True), stream, levels
                )
                row = o.update(op, delta, j + 1, values)
                if j == 0:
                    if (
                        learn.digest(delta.state_dict()) != check["optimiser_step"]
                        or row != check["first"]
                    ):
                        raise ArithmeticError("First update did not reproduce")
                    row["reproduced_first"] = 1
                rows.append(row)
                if j == 0 or len(rows) % 32 == 0:
                    print(
                        arm,
                        j + 1,
                        "ce",
                        round(row["ce"], 4),
                        "dist",
                        round(row["complete"], 4),
                        "elapsed",
                        round(d.NOW() - clock, 2),
                        "peak_MiB",
                        torch.cuda.max_memory_allocated() >> 20,
                        flush=True,
                    )
        if len(rows) % control.BEAT == 0:
            attempts[-1]["cost"] = c.cost(t)
            control.checkpoint(delta, op, rows, attempts, checkpoint, stamp)
    elapsed = d.NOW() - clock
    assert not delta.in_use
    trial.check_clean(net, test["base"])
    state = {k: v.detach().cpu().contiguous() for k, v in delta.state_dict().items()}
    r.check(arm, state["vectors"])
    assert learn.digest(state) != check["initial"] and rows[0]["reproduced_first"] == 1
    o.check_updates(rows, seq, turns)
    return state, rows, attempts, elapsed


def main(arm, pin, replay_pin):
    precision.fixed()
    path = s.trained(arm)
    name = "fit-" + arm
    ledger = s.A / (name + ".jsonl.gz")
    t = s.begin(name, True)
    if path.exists() or ledger.exists():
        raise FileExistsError("Terminal file already exists")
    test = s.read("trial", pin)
    matched = s.read("precision", replay_pin)
    assert test["passed"] and matched["passed"] and matched["trial"] == pin
    checked = matched["checks"][arm]
    assert checked["initial"] == test["checks"][arm]["initial"]
    assert checked["fixed"]["state"]["changed"] == 0
    assert checked["fixed"]["gradient"]["changed"] == 0
    test = dict(test, checks=matched["checks"])
    prefix = old.read("prefix", test["prefix"])
    prior = old.read("fit-ink", test["full"])
    assert prior["prefix"] == test["prefix"] and prior["order"] == prefix["order"]
    bound = matched["bindings"] | s.bind(
        s.path("precision"),
        s.A / "first-update.md",
        s.path("trial"),
        s.R / "fit.py",
        old.R / "fit.py",
        c.R / "fit.py",
    )
    stamp = c.digest(c.orjson.dumps([arm, bound], option=c.orjson.OPT_SORT_KEYS))
    gpu = {}
    with prepare.Planes("fit", old.FIT) as cache:
        tasks = Counter(t["task"] for t in cache.turns)
        assert tasks == prior["tasks"]
        with d.restore(old.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            resident = l.suffix_only(net)
            assert resident == test["resident"]
            levels = l.hierarchy("ink", net.lm_head.weight.device)
            assert l.describe(levels) == prior["groups"]
            state, rows, attempts, elapsed = run(
                net, arm, cache, levels, prefix, test, stamp, t
            )
    trace = c.rows(ledger, rows)
    weight = c.install(path, lambda fd: fd.write(save(state)))
    terminal = learn.digest(state)
    assert learn.digest(r.read(arm, digest=weight).state_dict()) == terminal
    s.publish(
        name,
        t,
        bound,
        arm=arm,
        trial=pin,
        precision=replay_pin,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        full=test["full"],
        prefix=test["prefix"],
        preflight=test["preflight"],
        base=test["base"],
        frozen=test["total"],
        resident_frozen=resident,
        trainable=r.COUNT,
        ratio=prior["trainable"] / r.COUNT,
        order=prefix["order"],
        peak_lr=o.PEAK,
        weights=weight,
        terminal=terminal,
        bytes=path.stat().st_size,
        ledger=trace,
        progress=attempts,
        gpu=gpu,
        tasks=tasks,
        training_s=elapsed,
        stamp=stamp,
        shared_prefix_cost=prefix["cost"],
        prefix_joules=prefix["gpu"]["whole_board_j"],
        totals=full.summarize(rows),
        blocks=[full.summarize(rows[i : i + 128]) for i in range(0, len(rows), 128)],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
