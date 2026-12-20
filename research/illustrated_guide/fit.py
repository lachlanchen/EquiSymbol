"""Compare address feedback with a visual state at the same marked position."""

from __future__ import annotations
import sys
import math

import torch
from safetensors.torch import save, load_file

from equisymbol.visual_dialogue import inline as m, network as n, reattach as vision
from research.visual_dialogue import (
    common as c,
    device,
    fit as restart,
    learn as directory,
)
from research.visual_library import fit as original
from . import choose as d, prepare, learn

TRIAL = d.E / "trial.json"
METHOD = d.E / "method.md"
FILES = (
    d.R / "fit.py",
    d.R / "learn.py",
    d.R / "capture.py",
    d.R / "traces.py",
    d.R / "grade.py",
    d.R / "rollout.py",
    d.history.R / "choose.py",
    c.M / "reattach.py",
    c.R.parent / "inline_glyphs/learn.py",
    c.R.parent / "inline_glyphs/traces.py",
    c.R.parent / "inline_glyphs/fit.py",
    c.M / "inline_reading.py",
    c.R / "responses.py",
    original.d.R / "ledger.py",
    original.d.R / "capture.py",
    "radial/stream_exchange.py",
)
COUNT = 6225920 + 2049


def files(arm):
    if arm not in vision.ARMS:
        raise ValueError(arm)
    return (
        d.E / (arm + ".json"),
        d.E / (arm + ".updates.jsonl.gz"),
        d.W / (arm + ".safetensors"),
        d.W / (arm + ".resume"),
    )


def inputs(method, planes, parent):
    rec = c.read(prepare.LABEL, planes)
    if rec["bindings"] != prepare.pins(rec["sources"]):
        raise ValueError("Unexpected inputs")
    previous = original.check(parent)
    assert rec["sources"] and previous["planes"] == prepare.mx.PAGE_PIN
    all_files = {
        **rec["bindings"],
        **previous["bindings"],
        **c.pins(
            [
                *device.DEVICE_CODE,
                *FILES,
                c.R / "fit.py",
                c.R / "learn.py",
                original.d.R / "fit.py",
                original.d.R / "learn.py",
            ]
        ),
        str(prepare.LABEL): planes,
        str(METHOD): method,
        str(original.FIT): parent,
    }
    c.verify(all_files)
    return all_files


@torch.no_grad()
def equivalent(trunk, cache, writer, group, *, blocks=n.BLOCKS):
    records, payload, starts = learn.original.get(trunk, cache, group)
    with writer.active(trunk):

        def attach():
            return vision.training(
                trunk, writer.ids, records, payload["input_ids"], writer.condition
            )

        with attach():
            full = n.full(trunk, payload).last_hidden_state
        with attach():
            states = n.encode(trunk, payload, blocks=blocks)
        sliced = n.complete(trunk, states, payload["position_ids"], blocks=blocks)
        gap = (sliced - full).abs().max().item()
        ids = payload["input_ids"]
        changes = 0
        for i, (row, q) in enumerate(zip(records, starts, strict=True)):
            cells = ids[i, q : q + len(row["y"]) - 1]
            changes += cells.numel()
            cells.copy_((cells + 49) % m.surface.CONTENT)
        with attach():
            other = n.full(trunk, payload).last_hidden_state
        leak = max(
            (full[i, :q] - other[i, :q]).abs().max().item()
            for i, q in enumerate(starts)
        )
        if gap or leak or not changes:
            raise ArithmeticError((gap, leak, changes))
    return dict(split=gap, causal=leak, changes=changes, positions=ids.numel())


def parent_state(parent, trunk):
    info = c.read(original.FIT, parent)
    state = load_file(c.check(original.WEIGHTS, info["weights"]))
    assert info["terminal"] == directory.digest(state)
    assert trunk.language_model.embed_tokens.weight.shape == (m.surface.SIZE, 2048)
    return state


def trial(method, planes, parent):
    start = c.start()
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    binding = inputs(method, planes, parent)
    gpu = {}
    checks = {}
    with prepare.Data(planes) as cache:
        plan = learn.order(cache.turns)
        info = learn.original.summary(cache.turns, plan)

        def space(group):
            return len(group) * max(learn.original.size(cache.turns[k]) for k in group)

        groups = [g for step in plan for g in step]
        wide = max(groups, key=space)
        dense = max(groups, key=lambda g: sum(len(cache.turns[k]["y"]) for k in g))
        step = max(plan, key=lambda s: sum(space(g) for g in s))
        with device.open_reader(gpu) as trunk:
            parent_weights = parent_state(parent, trunk)
            for arm in vision.ARMS:
                net, op = learn.initialize(trunk, arm, parent_weights, len(plan))
                initial = directory.digest(net.state_dict())
                assert (
                    net.update.begin == 18
                    and sum(t.numel() for t in net.parameters()) == COUNT
                )
                pre = [equivalent(trunk, cache, net, g) for g in (wide, dense)]
                row = learn.update(trunk, net, op, cache, step, 1, len(plan))
                assert all(
                    r["exp_avg"].dtype == torch.float32 for r in op.state.values()
                )
                assert (
                    all(p.grad is not None for p in net.parameters())
                    and net.switch.weight.abs().sum().item() > 0
                )
                post = [equivalent(trunk, cache, net, g) for g in (wide, dense)]
                terminal = directory.digest(net.state_dict())
                assert terminal != initial
                fresh, _ = learn.initialize(trunk, arm, parent_weights, len(plan))
                assert directory.digest(fresh.state_dict()) == initial
                checks[arm] = dict(
                    initial=initial,
                    discarded=terminal,
                    before=pre,
                    after=post,
                    update=row,
                )
                del net, op, fresh
            assert (
                len({r["initial"] for r in checks.values()}) == 1
                and len({r["discarded"] for r in checks.values()}) == 2
            )
    assert gpu["base"] == c.read(original.FIT, parent)["gpu"]["base"]
    assert binding == inputs(method, planes, parent)
    spec = dict(
        bindings=binding,
        method=method,
        planes=planes,
        parent=parent,
        gpu=gpu,
        order=info,
        checks=checks,
        parameters=COUNT,
        cost=c.cost(start),
    )
    print("trial", c.save(TRIAL, spec), gpu["allocated_peak"], info)


def audit(rows, plan, turns):
    if len(rows) != len(plan):
        raise ValueError("Incomplete course")
    for i, (r, step) in enumerate(zip(rows, plan, strict=True), 1):
        assert r["step"] == i and r["lr"] == learn.rate(i, len(plan))
        expected = [turns[k] for g in step for k in g]
        assert len(expected) == learn.BATCH
        assert r["labels"] == sum(len(t["y"]) - int(t["supplied"]) for t in expected)
        assert r["photos"] == sum(t["photos"] - int(t["supplied"]) for t in expected)
        assert 0 <= r["photo_correct"] <= r["photos"]
        assert 0 <= r["correct"] - r["photo_correct"] <= r["labels"] - r["photos"]
        assert all(math.isfinite(v) and v >= 0 for v in r.values())


def run(trunk, cache, arm, plan, trial, progress, stamp, clock):
    net, op = learn.initialize(
        trunk, arm, parent_state(trial["parent"], trunk), len(plan)
    )
    initial = trial["checks"][arm]["initial"]
    assert directory.digest(net.state_dict()) == initial
    rows, attempts = (
        restart.restore(net, op, progress, stamp) if progress.exists() else ([], [])
    )
    if len(rows) > len(plan):
        raise ValueError("Invalid recovery")
    attempts.append(dict(start=len(rows)))
    t = device.tick()
    for i, step in enumerate(plan[len(rows) :], len(rows) + 1):
        r = learn.update(trunk, net, op, cache, step, i, len(plan))
        rows.append(r)
        if i <= 2 or i % 16 == 0:
            print(
                arm,
                i,
                *(round(r[k], 6) for k in ("ce", "token_nats", "photo_nats", "norm")),
                torch.cuda.max_memory_allocated(),
                round(device.tick() - t, 2),
                flush=True,
            )
        if i % restart.BEAT == 0:
            attempts[-1].update(cost=c.cost(clock), through=i)
            restart.checkpoint(net, op, rows, attempts, progress, stamp)
    seconds = device.tick() - t
    audit(rows, plan, cache.turns)
    assert not net.update.in_use and not any(
        p.requires_grad or p.grad is not None for p in trunk.parameters()
    )
    state = {k: x.detach().cpu().contiguous() for k, x in net.state_dict().items()}
    if any(
        x.dtype != torch.float32 or not torch.isfinite(x).all() for x in state.values()
    ):
        raise ArithmeticError("Unsafe weights")
    assert (
        directory.digest(state) != initial
        and sum(x.numel() for x in state.values()) == COUNT
    )
    return rows, state, seconds, attempts


def fit(arm, pin):
    clock = c.start()
    record, ledger, weights, progress = files(arm)
    if any(p.exists() for p in (record, ledger, weights)):
        raise FileExistsError(record)
    trial = c.read(TRIAL, pin)
    assert (
        inputs(trial["method"], trial["planes"], trial["parent"]) == trial["bindings"]
    )
    binding = {**trial["bindings"], str(TRIAL): pin}
    stamp = c.digest(c.orjson.dumps([arm, binding], option=c.orjson.OPT_SORT_KEYS))
    gpu = {}
    with prepare.Data(trial["planes"]) as cache:
        plan = learn.order(cache.turns)
        assert learn.original.summary(cache.turns, plan) == trial["order"]
        with device.open_reader(gpu) as trunk:
            rows, state, seconds, attempts = run(
                trunk, cache, arm, plan, trial, progress, stamp, clock
            )
    assert trial["gpu"]["base"] == gpu["base"]
    c.verify(binding)
    updates = c.rows(ledger, rows)
    assert list(c.consume(ledger, updates)) == rows
    weight = c.install(
        weights, lambda out: out.write(save(dict(sorted(state.items()))))
    )
    final = directory.digest(load_file(c.check(weights, weight)))
    assert final == directory.digest(state)
    receipt = dict(
        bindings=binding,
        arm=arm,
        trial=pin,
        parent=trial["parent"],
        stamp=stamp,
        requests=cache.meta["sources"],
        planes=trial["planes"],
        initial=trial["checks"][arm]["initial"],
        terminal=final,
        weights=weight,
        weight_bytes=weights.stat().st_size,
        order=trial["order"],
        parameters=COUNT,
        updates=updates,
        attempts=attempts,
        gpu=gpu,
        training_s=seconds,
        cost=c.cost(clock),
    )
    print("fit", c.save(record, receipt), weight, receipt["cost"])


def check(arm, pin):
    path, ledger, weights, _ = files(arm)
    spec = c.read(path, pin)
    trial = c.read(TRIAL, spec["trial"])
    assert spec["arm"] == arm and spec["parent"] == trial["parent"]
    assert spec["order"] == trial["order"] and spec["parameters"] == COUNT
    assert spec["bindings"] == {
        **inputs(trial["method"], trial["planes"], trial["parent"]),
        str(TRIAL): spec["trial"],
    }
    assert spec["initial"] == trial["checks"][arm]["initial"] != spec["terminal"]
    assert (
        directory.digest(load_file(c.check(weights, spec["weights"])))
        == spec["terminal"]
    )
    c.check(ledger, spec["updates"])
    return spec


if __name__ == "__main__":
    {"trial": trial, "fit": fit}[sys.argv[1]](*sys.argv[2:])
