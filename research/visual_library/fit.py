"""One externally pinned schedule. Only the final parameters reach inference."""

import sys

from safetensors.torch import load_file, save
import torch

from equisymbol.visual_dialogue import network as n
from research.visual_dialogue import common as c, device, fit as restart
from . import prepare, learn, choose as d

CODE = (
    d.R / "fit.py",
    d.R / "learn.py",
    c.M / "library.py",
    c.R / "fit.py",
    c.R / "learn.py",
)
SCHEDULE = d.E / "method.md"
TRIAL = d.E / "trial.json"
FIT = d.E / "fit.json"
STEPS = d.E / "updates.jsonl.gz"
WEIGHTS = d.W / "book.safetensors"
PROGRESS = d.W / "continuation"


def inputs(method, planes):
    rec = c.read(prepare.LABEL, planes)
    if rec["bindings"] != prepare.pins(rec["requests"]):
        raise ValueError("Unrecognized book inputs")
    files = {
        **rec["bindings"],
        **c.pins((*CODE, *device.DEVICE_CODE)),
        str(SCHEDULE): method,
        str(prepare.LABEL): planes,
    }
    c.verify(files)
    return files


@torch.no_grad()
def equivalent(trunk, cache, delta, group, *, blocks=n.BLOCKS):
    records, payload, starts = learn.get(trunk, cache, group)
    with delta.apply_to(trunk):
        full = n.full(trunk, payload).last_hidden_state
        states = n.encode(trunk, payload, blocks=blocks)
        sliced = n.complete(trunk, states, payload["position_ids"], blocks=blocks)
        error = (full - sliced).abs().max().item()
        ids = payload["input_ids"]
        changes = 0
        for i, (r, q) in enumerate(zip(records, starts, strict=True)):
            cells = ids[i, q : q + len(r["y"]) - 1]
            changes += cells.numel()
            cells.copy_((cells + 9) % 151643)
        other = n.full(trunk, payload).last_hidden_state
        leak = max(
            (full[i, :q] - other[i, :q]).abs().max().item()
            for i, q in enumerate(starts)
        )
        if error or leak or not changes:
            raise ArithmeticError(f"Split error {error} or causal error {leak}")
    return dict(split=error, causal=leak, changes=changes, positions=ids.numel())


def trial(method, planes):
    start = c.start()
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    binding = inputs(method, planes)
    gpu = {}
    with prepare.Data(planes) as cache:
        data = cache.turns
        plan = learn.order(data)
        info = learn.summary(data, plan)

        def space(g):
            return len(g) * max(learn.size(data[i]) for i in g)

        step = max(plan, key=lambda b: sum(space(g) for g in b))
        groups = [
            max(
                (g for b in plan for g in b if bool(data[g[0]]["count"]) == flag),
                key=space,
            )
            for flag in (False, True)
        ]
        with device.open_reader(gpu) as trunk:
            delta, op = learn.initialize(trunk)
            initial = learn.parent.digest(delta.state_dict())
            size = sum(p.numel() for p in delta.parameters())
            assert size == 6225920 and delta.begin == 18
            before = [equivalent(trunk, cache, delta, g) for g in groups]
            discard = learn.update(trunk, delta, op, cache, step, 1)
            assert all(x["exp_avg"].dtype == torch.float32 for x in op.state.values())
            after = [equivalent(trunk, cache, delta, g) for g in groups]
            assert learn.parent.digest(delta.state_dict()) != initial
            fresh, _ = learn.initialize(trunk)
            assert learn.parent.digest(fresh.state_dict()) == initial
    assert binding == inputs(method, planes)
    result = dict(
        bindings=binding,
        method=method,
        planes=planes,
        initial=initial,
        parameters=size,
        before=before,
        after=after,
        discard=discard,
        gpu=gpu,
        order=info,
        cost=c.cost(start),
    )
    print("trial", c.save(TRIAL, result), info, before, after, gpu["allocated_peak"])


def audit(rows, plan, turns):
    if len(rows) != len(plan) or len(rows) != learn.STEPS:
        raise ValueError("Incomplete schedule")
    for i, (r, step) in enumerate(zip(rows, plan, strict=True), 1):
        assert r["step"] == i and r["lr"] == learn.rate(i)
        for field, flag in (("title", False), ("page", True)):
            total = sum(
                len(turns[k]["y"])
                for g in step
                for k in g
                if bool(turns[k]["count"]) == flag
            )
            record = r[field]
            assert total == record["labels"] and 0 <= record["correct"] <= total
            assert record["ce"] >= 0 and record["token_nats"] >= 0


def perform(trunk, cache, plan, spec, stamp, clock):
    net, op = learn.initialize(trunk)
    assert learn.parent.digest(net.state_dict()) == spec["initial"]
    rows, attempts = (
        restart.restore(net, op, PROGRESS, stamp) if PROGRESS.exists() else ([], [])
    )
    if len(rows) > len(plan):
        raise ValueError("Continuation beyond the final step")
    attempts.append(dict(start=len(rows)))
    tick = device.tick()
    for i, step in enumerate(plan[len(rows) :], len(rows) + 1):
        row = learn.update(trunk, net, op, cache, step, i)
        rows.append(row)
        if i <= 2 or i % 16 == 0:
            print(
                "update",
                i,
                round(row["title"]["ce"], 6),
                round(row["page"]["ce"], 6),
                round(row["norm"], 4),
                torch.cuda.max_memory_allocated(),
                round(device.tick() - tick, 2),
                flush=True,
            )
        if i % restart.BEAT == 0:
            attempts[-1].update(cost=c.cost(clock), through=i)
            restart.checkpoint(net, op, rows, attempts, PROGRESS, stamp)
    elapsed = device.tick() - tick
    audit(rows, plan, cache.turns)
    assert not net.in_use and not any(
        p.requires_grad or p.grad is not None for p in trunk.parameters()
    )
    state = {k: x.detach().cpu().contiguous() for k, x in net.state_dict().items()}
    if any(
        x.dtype != torch.float32 or not torch.isfinite(x).all() for x in state.values()
    ):
        raise ArithmeticError("Unstable terminal state")
    assert (
        learn.parent.digest(state) != spec["initial"]
        and sum(t.numel() for t in state.values()) == spec["parameters"]
    )
    return rows, state, elapsed, attempts


def fit(pin):
    start = c.start()
    for path in (STEPS, FIT, WEIGHTS):
        if path.exists():
            raise FileExistsError(path)
    spec = c.read(TRIAL, pin)
    assert inputs(spec["method"], spec["planes"]) == spec["bindings"]
    files = {**spec["bindings"], str(TRIAL): pin}
    stamp = c.digest(c.orjson.dumps(files, option=c.orjson.OPT_SORT_KEYS))
    gpu = {}
    with prepare.Data(spec["planes"]) as cache:
        plan = learn.order(cache.turns)
        assert learn.summary(cache.turns, plan) == spec["order"]
        with device.open_reader(gpu) as trunk:
            rows, state, elapsed, attempts = perform(
                trunk, cache, plan, spec, stamp, start
            )
    assert gpu["base"] == spec["gpu"]["base"]
    c.verify(files)
    ledger = c.rows(STEPS, rows)
    assert list(c.consume(STEPS, ledger)) == rows
    weight = c.install(
        WEIGHTS, lambda out: out.write(save(dict(sorted(state.items()))))
    )
    terminal = learn.parent.digest(load_file(c.check(WEIGHTS, weight)))
    assert terminal == learn.parent.digest(state)
    record = dict(
        bindings=files,
        trial=pin,
        stamp=stamp,
        requests=cache.meta["requests"],
        planes=spec["planes"],
        initial=spec["initial"],
        terminal=terminal,
        weights=weight,
        weight_bytes=WEIGHTS.stat().st_size,
        parameters=spec["parameters"],
        order=spec["order"],
        updates=ledger,
        attempts=attempts,
        gpu=gpu,
        training_s=elapsed,
        cost=c.cost(start),
    )
    print("terminal", c.save(FIT, record), weight, record["cost"])


def check(pin):
    result = c.read(FIT, pin)
    spec = c.read(TRIAL, result["trial"])
    assert result["bindings"] == {
        **inputs(spec["method"], spec["planes"]),
        str(TRIAL): result["trial"],
    }
    assert result["order"] == spec["order"] and result["initial"] != result["terminal"]
    assert result["order"]["steps"] == learn.STEPS
    c.check(STEPS, result["updates"])
    assert result["terminal"] == learn.parent.digest(
        load_file(c.check(WEIGHTS, result["weights"]))
    )
    return result


if __name__ == "__main__":
    {"trial": trial, "fit": fit}[sys.argv[1]](*sys.argv[2:])
