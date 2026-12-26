"""Train the registered visual memory once, preserving causal output histories."""

from collections import Counter
from time import perf_counter
import sys
import torch
from safetensors.torch import save

from equisymbol.visual_dialogue import visual_values as v
from research.ink_prediction import study as old, fit as ink, learner as l, bank
from research.reading_field import study as d
from research.reading_rotation import precision
from research.visual_dialogue import blocks, common as c, fit as control, learn, prepare
from . import study as s, trial


def run(net, arm, turns, levels, spec, probe, stamp, t):
    device = net.lm_head.weight.device
    memory, op = trial.fresh(arm, device)
    assert learn.digest(memory.state_dict()) == probe["initial"]
    seq, summary = l.order(turns)
    assert summary == spec["order"]
    path = s.W / (arm + "-optimizer.pt")
    rows, attempts = (
        control.restore(memory, op, path, stamp) if path.exists() else ([], [])
    )
    start = len(rows)
    assert start % blocks.STRIDE == 0
    attempts.append(dict(resumed=start, cost=None))
    now = perf_counter()
    for i, entry in zip(range(0, len(seq), blocks.STRIDE), spec["blocks"], strict=True):
        if i < start:
            continue
        group = seq[i : i + blocks.STRIDE]
        with blocks.reader(bank.CACHE / blocks.file(i), entry["block"], i, group) as fd:
            for j, parts in enumerate(group, i):
                stream = trial.cases(fd, turns, j, parts, device)
                row = trial.update(net, memory, op, stream, levels, j + 1)
                if j == 0:
                    assert row == probe["first"]
                    assert learn.digest(memory.state_dict()) == probe["updated"]
                rows.append(row)
                if j == 0 or len(rows) % 32 == 0:
                    print(
                        arm,
                        len(rows),
                        "ce",
                        round(row["ce"], 4),
                        "distance",
                        round(row["complete"], 4),
                        "s",
                        round(perf_counter() - now, 2),
                        "peak_MiB",
                        torch.cuda.max_memory_allocated() >> 20,
                        flush=True,
                    )
        if len(rows) % control.BEAT == 0:
            attempts[-1]["cost"] = c.cost(t)
            control.checkpoint(memory, op, rows, attempts, path, stamp)
    elapsed = perf_counter() - now
    ink.audit(rows, seq, turns, "ink")
    assert len(rows) == 2048 and rows[0] == probe["first"]
    assert not memory.busy and not trial.document(net)
    assert sum(r["labels"] for r in rows) == 589192
    images = sum(len(r["student"]["planes"]) for r in turns)
    patches = sum(p["n"] for r in turns for p in r["student"]["planes"])
    assert (
        sum(r["images"] for r in rows) == images
        and sum(r["patches"] for r in rows) == patches
    )
    return dict(
        state={
            k: p.detach().cpu().contiguous() for k, p in memory.state_dict().items()
        },
        rows=rows,
        attempts=attempts,
        seconds=elapsed,
        images=images,
        patches=patches,
    )


def main(arm, pin):
    precision.fixed()
    name = "fit-" + arm
    t = s.begin(name, True)
    f = s.trained(arm)
    ledger = s.A / (name + ".jsonl.gz")
    if f.exists() or ledger.exists():
        raise FileExistsError(f)
    test = s.read("trial", pin)
    assert test["passed"] and test["checks"][arm]["restored"]
    spec = old.read("prefix", test["prefix"])
    prior = old.read("fit-ink", test["ink"])
    assert prior["prefix"] == test["prefix"] and prior["order"] == spec["order"]
    bindings = test["bindings"] | s.bind(
        s.path("trial"), s.R / "fit.py", old.R / "fit.py", c.R / "fit.py"
    )
    stamp = c.digest(c.orjson.dumps([arm, bindings], option=c.orjson.OPT_SORT_KEYS))
    gpu = {}
    with prepare.Planes("fit", old.FIT) as cache, d.restore(old.FOLDER, gpu) as (
        net,
        proc,
    ):
        prepare.address(proc)
        tasks = Counter(r["task"] for r in cache.turns)
        assert tasks == prior["tasks"] and len(cache.turns) == 32768
        size = l.suffix_only(net)
        assert size == test["resident"]
        levels = l.hierarchy("ink", net.lm_head.weight.device)
        assert l.describe(levels) == prior["groups"]
        result = run(net, arm, cache.turns, levels, spec, test["checks"][arm], stamp, t)
    state = result.pop("state")
    terminal = learn.digest(state)
    assert terminal != test["checks"][arm]["initial"]
    assert all(param.isfinite().all() for param in state.values())
    rows = result.pop("rows")
    log = c.rows(ledger, rows)
    w = c.install(f, lambda out: out.write(save(state)))
    assert learn.digest(v.read(arm, w).state_dict()) == terminal
    s.publish(
        name,
        t,
        bindings,
        arm=arm,
        trial=pin,
        preflight=test["preflight"],
        ink=test["ink"],
        prefix=test["prefix"],
        shared_prefix_cost=spec["cost"],
        prefix_joules=spec["gpu"]["whole_board_j"],
        trainable=v.COUNT,
        ratio=prior["trainable"] / v.COUNT,
        deterministic=True,
        order=spec["order"],
        frozen=gpu["parameters"],
        resident_frozen=size,
        weights=w,
        terminal=terminal,
        bytes=f.stat().st_size,
        ledger=log,
        gpu=gpu,
        tasks=tasks,
        stamp=stamp,
        totals=ink.summarize(rows),
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
