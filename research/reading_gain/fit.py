"""Fit the normalisation gains and export only the stored gain vectors."""

from collections import Counter
import sys
import torch
from safetensors.torch import save, load_file
from research.visual_dialogue import blocks, common as c, fit as control, learn, prepare
from research.reading_field import study as d
from research.ink_prediction import learner as l, fit as prior, study as old, bank
from equisymbol.visual_dialogue import reading_gain as g
from . import study as s, optimise as o


def run(net, cache, levels, spec, trial, checkpoint, stamp, clock):
    gpu = net.lm_head.weight.device
    turns = cache.turns
    seq, stats = l.order(turns)
    assert spec["order"] == stats
    delta, op = o.fresh(gpu)
    assert learn.digest(delta.state_dict()) == trial["initial"]
    count = sum(p.numel() for p in delta.parameters())
    assert count == g.COUNT
    resident = l.suffix_only(net)
    g.valid(g.snapshot(net.model))
    assert (
        resident == trial["resident"]
        and g.identity(g.snapshot(net.model)) == trial["base"]
    )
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
                row = o.step(net, delta, op, stream, levels, j + 1)
                if j + 1 <= learn.WARM or (j + 1) % 128 == 0:
                    saved = g.stacked(delta.freeze(net.model))
                    row["deployed_moves"] = int(
                        (saved != g.stacked(g.snapshot(net.model))).sum()
                    )
                if j == 0:
                    if row["deployed_moves"] != trial["changed"]:
                        raise ArithmeticError(
                            "First deployed step differs from preflight"
                        )
                    row["reproduced_first"] = int(
                        learn.digest(delta.state_dict()) == trial["optimiser_step"]
                    )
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
    assert learn.digest(state) != trial["initial"]
    assert g.identity(g.snapshot(net.model)) == trial["base"]
    live = delta.freeze(net.model)
    assert g.identity(live) != trial["base"]
    return (
        state,
        {k: v.cpu() for k, v in live.items()},
        rows,
        attempts,
        elapsed,
        resident,
    )


def main(pin, full):
    start = s.begin("fit", True)
    check = s.read("trial", pin)
    assert (
        check["discarded"] and check["exact_merged"] and check["exact_before_and_after"]
    )
    prior_fit = old.read("fit-ink", full)
    prefix = old.read("prefix", check["prefix"])
    assert (
        prior_fit["prefix"] == check["prefix"] and prior_fit["order"] == prefix["order"]
    )
    assert prior_fit["trainable"] == g.COUNT * 148
    bindings = check["bindings"] | s.bind(
        s.path("trial"),
        old.path("fit-ink"),
        s.R / "fit.py",
        old.R / "fit.py",
        c.R / "fit.py",
    )
    stamp = c.digest(c.orjson.dumps(bindings, option=c.orjson.OPT_SORT_KEYS))
    checkpoint = s.W / "optimizer.pt"
    if any(f.exists() for f in (s.PRIVATE, s.LEDGER, s.FILE)):
        raise FileExistsError("A terminal file already exists")
    gpu = {}
    with prepare.Planes("fit", old.FIT) as cache:
        tasks = Counter(t["task"] for t in cache.turns)
        assert tasks == prior_fit["tasks"]
        with d.restore(old.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            levels = l.hierarchy("ink", net.lm_head.weight.device)
            assert l.describe(levels) == prior_fit["groups"]
            state, weights, rows, attempts, wall, resident = run(
                net, cache, levels, prefix, check, checkpoint, stamp, start
            )
        o.check_updates(rows, learn.plan(cache.turns), cache.turns)
    trace = c.rows(s.LEDGER, rows)
    drive = c.install(s.PRIVATE, lambda stream: stream.write(save(state)))
    sha = c.install(s.FILE, lambda stream: stream.write(save(weights)))
    assert learn.digest(load_file(s.PRIVATE)) == learn.digest(state)
    terminal = g.identity(weights)
    assert g.identity(g.read(digest=sha)) == terminal
    s.publish(
        "fit",
        start,
        bindings,
        trial=pin,
        full=full,
        prefix=check["prefix"],
        preflight=check["preflight"],
        base=check["base"],
        initial=check["initial"],
        trainable=g.COUNT,
        ratio=prior_fit["trainable"] / g.COUNT,
        resident_frozen=resident,
        order=prefix["order"],
        peak_lr=o.PEAK,
        coordinates=drive,
        weights=sha,
        terminal=terminal,
        bytes=s.FILE.stat().st_size,
        ledger=trace,
        progress=attempts,
        gpu=gpu,
        tasks=tasks,
        training_s=wall,
        stamp=stamp,
        shared_prefix_cost=prefix["cost"],
        prefix_joules=prefix["gpu"]["whole_board_j"],
        totals=prior.summarize(rows),
        blocks=[prior.summarize(rows[i : i + 128]) for i in range(0, len(rows), 128)],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
