"""Two 24,576-request histories with the same initial book reader and choice of unit."""

import sys
from safetensors.torch import load_file, save
import torch

from research.visual_dialogue import common as c, device, fit as restart
from research.visual_library import fit as parent
from research.inline_glyphs import fit as old
from . import choose as d, learn, prepare

TRIAL = d.E / "trial.json"
CODE = [
    d.P / "fit.py",
    d.P / "learn.py",
    *old.FILES,
    "research/inline_glyphs/fit.py",
    "research/inline_glyphs/learn.py",
    *parent.CODE,
    *device.DEVICE_CODE,
]


def locations(arm):
    if arm not in prepare.ARMS:
        raise ValueError(arm)
    return (
        d.E / (arm + ".json"),
        d.E / (arm + ".jsonl.gz"),
        d.W / (arm + ".safetensors"),
        d.W / (arm + "-checkpoint"),
    )


def check_inputs(source, planes):
    previous = parent.check(source)
    meta = c.read(prepare.LABEL, planes)
    assert meta["bindings"] == prepare.pins()
    files = {
        **meta["bindings"],
        **previous["bindings"],
        **c.pins(CODE),
        str(prepare.LABEL): planes,
        str(parent.FIT): source,
    }
    c.verify(files)
    return files, previous


def setup(trunk, spec):
    state = old.parent_state(spec["parent"], trunk)
    net, op = learn.initialize(trunk, state, learn.STEPS)
    initial = learn.base.parent.digest(net.state_dict())
    if (
        spec.get("initial", initial) != initial
        or net.update.begin != 18
        or op.state
        or sum(t.numel() for t in net.parameters()) != old.COUNT
    ):
        raise ValueError("Unexpected initial weights")
    return net, op, initial


@torch.no_grad()
def audit_loss(trunk, net, cache, g):
    rows, payload, starts = learn.base.get(trunk, cache, g)
    with net.active(trunk):
        h = learn.n.full(trunk, payload).last_hidden_state
        amount, _ = learn.loss(trunk, net, h, starts, rows, cache.digits)
        codes = torch.as_tensor(cache.digits, device=h.device)
        count = 0
        gold = 0.0
        for i, (q, row) in enumerate(zip(starts, rows, strict=True)):
            expected = list(payload["input_ids"][i, q : q + len(row["y"]) - 1].tolist())
            assert expected == row["y"][:-1]
            states = h[i, q - 1 : q - 1 + len(row["y"])]
            scores = learn.library.score(trunk, codes, states)[:, : 1 + row["count"]]
            p = scores.double().softmax(1)
            gate = net.switch(states).double().sigmoid()
            for j, (token, flag) in enumerate(zip(row["y"], row["flags"], strict=True)):
                mass = p[j, cache.digits.index(token)]
                if flag >= 0:
                    count += 1
                    mass = mass * (gate[j] if flag else 1 - gate[j])
                gold -= mass.log() / len(row["y"])
        gap = abs(gold.item() - amount.item())
        if gap >= 1e-4:
            raise ArithmeticError("Direct and factored likelihoods differ")
    return dict(loss_gap=gap, choices=count, labels=sum(len(r["y"]) for r in rows))


def trial(source, planes):
    start = c.start()
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    files, previous = check_inputs(source, planes)
    base = dict(parent=source, planes=planes, parameters=old.COUNT)
    gpu = {}
    checks = {}
    with device.open_reader(gpu) as trunk:
        for arm in prepare.ARMS:
            with prepare.Data(planes, arm) as cache:
                plan, info = learn.schedule(cache.turns)
                rows = cache.turns

                def space(g):
                    return len(g) * max(learn.base.size(rows[k]) for k in g)

                controls = [
                    g
                    for step in plan
                    for g in step
                    if any(len(rows[k]["y"]) > 1 for k in g)
                ]
                largest = max(plan, key=lambda step: sum(space(g) for g in step))
                wide = max(controls, key=space)
                typed = max(
                    controls, key=lambda g: sum(rows[k]["flags"].count(1) for k in g)
                )
                net, op, base["initial"] = setup(trunk, base)
                parity = [old.equivalent(trunk, cache, net, g) for g in (wide, typed)]
                direct = audit_loss(trunk, net, cache, typed)
                first = learn.update(trunk, net, op, cache, largest, 1)
                assert learn.base.parent.digest(net.state_dict()) != base["initial"]
                assert all(
                    r["exp_avg"].dtype == torch.float32 for r in op.state.values()
                )
                assert direct["choices"] > 0
                after = audit_loss(trunk, net, cache, typed)
                checks[arm] = dict(
                    order=info, trial=first, checks=parity, loss=[direct, after]
                )
                del net, op
        setup(trunk, base)
    assert gpu["base"] == previous["gpu"]["base"]
    x, y = (checks[k]["order"] for k in prepare.ARMS)
    assert x["assignments"] == y["assignments"] and x["choices"] == 2 * y["choices"]
    assert x["labels"] > y["labels"] and x["steps"] == y["steps"] == learn.STEPS
    c.verify(files)
    receipt = dict(**base, arms=checks, bindings=files, gpu=gpu, cost=c.cost(start))
    print("verified", c.save(TRIAL, receipt), gpu["allocated_peak"], receipt["cost"])


def run(arm, pin):
    clock = c.start()
    out, log, weight, progress = locations(arm)
    for file in (out, log, weight):
        if file.exists():
            raise FileExistsError(file)
    spec = c.read(TRIAL, pin)
    files, old = check_inputs(spec["parent"], spec["planes"])
    assert files == spec["bindings"] and old["parameters"] + 2049 == spec["parameters"]
    stamp = c.digest(pin + "/" + arm)
    gpu = {}
    with prepare.Data(spec["planes"], arm) as cache:
        plan, info = learn.schedule(cache.turns)
        assert spec["arms"][arm]["order"] == info
        with device.open_reader(gpu) as trunk:
            net, op, _ = setup(trunk, spec)
            rows, attempts = (
                restart.restore(net, op, progress, stamp)
                if progress.exists()
                else ([], [])
            )
            if len(rows) > len(plan):
                raise ValueError("Unexpected progress")
            attempts.append(dict(start=len(rows)))
            now = device.tick()
            for i, step in enumerate(plan[len(rows) :], len(rows) + 1):
                r = learn.update(trunk, net, op, cache, step, i)
                rows.append(r)
                if i % 16 == 0 or i < 3:
                    print(
                        arm,
                        i,
                        round(r["address"], 6),
                        round(r["unit"], 6),
                        round(r["norm"], 5),
                        round(device.tick() - now, 2),
                        torch.cuda.max_memory_allocated(),
                        flush=True,
                    )
                if i % restart.BEAT == 0:
                    attempts[-1].update(through=i, cost=c.cost(clock))
                    restart.checkpoint(net, op, rows, attempts, progress, stamp)
            elapsed = device.tick() - now
            learn.audit(rows, plan, cache.turns)
            assert not net.update.in_use and not any(
                t.requires_grad or t.grad is not None for t in trunk.parameters()
            )
            state = {
                k: t.detach().cpu().contiguous() for k, t in net.state_dict().items()
            }
            assert sum(t.numel() for t in state.values()) == spec["parameters"]
            if any(
                t.dtype != torch.float32 or not torch.isfinite(t).all()
                for t in state.values()
            ):
                raise ArithmeticError("Unstable updated state")
    assert gpu["base"] == old["gpu"]["base"]
    digest = learn.base.parent.digest(state)
    if digest == spec["initial"]:
        raise ValueError("No learning")
    c.verify(files)
    ledger = c.rows(log, rows)
    assert list(c.consume(log, ledger)) == rows
    saved = c.install(
        weight, lambda stream: stream.write(save(dict(sorted(state.items()))))
    )
    assert learn.base.parent.digest(load_file(c.check(weight, saved))) == digest
    result = dict(
        trial=pin,
        parent=spec["parent"],
        arm=arm,
        order=info,
        attempts=attempts,
        initial=spec["initial"],
        terminal=digest,
        weights=saved,
        parameters=spec["parameters"],
        weight_bytes=weight.stat().st_size,
        updates=ledger,
        gpu=gpu,
        training_s=elapsed,
        cost=c.cost(clock),
    )
    print("restored", c.save(out, result), saved, result["cost"], flush=True)


def check(arm, pin):
    out, log, weight, _ = locations(arm)
    result = c.read(out, pin)
    spec = c.read(TRIAL, result["trial"])
    assert result["arm"] == arm and result["parent"] == spec["parent"]
    c.verify(spec["bindings"])
    assert result["order"] == spec["arms"][arm]["order"]
    assert result["initial"] == spec["initial"] != result["terminal"]
    assert result["terminal"] == learn.base.parent.digest(
        load_file(c.check(weight, result["weights"]))
    )
    assert len(list(c.consume(log, result["updates"]))) == learn.STEPS
    return result


if __name__ == "__main__":
    if sys.argv[1] == "trial":
        trial(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
