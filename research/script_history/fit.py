"""Continue one verified book reader on each of two matched streams."""

import sys
from safetensors.torch import load_file, save
import torch

from research.visual_dialogue import common as c, device, fit as restart
from research.visual_library import learn, fit as parent
from . import choose as d, order, prepare

TRIAL = d.E / "trial.json"
CODE = [d.R / "fit.py", d.R / "order.py", *parent.CODE, *device.DEVICE_CODE]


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
    initial = parent.check(source)
    meta = c.read(prepare.LABEL, planes)
    assert meta["bindings"] == prepare.pins(meta["source"])
    files = {
        **meta["bindings"],
        **c.pins(CODE),
        str(prepare.LABEL): planes,
        str(parent.FIT): source,
        str(parent.WEIGHTS): initial["weights"],
    }
    c.verify(files)
    return files, initial


def setup(trunk, spec):
    net, op = learn.initialize(trunk)
    net.load_state_dict(load_file(parent.WEIGHTS), strict=True)
    if not (
        learn.parent.digest(net.state_dict()) == spec["initial"]
        and net.begin == 18
        and not op.state
    ):
        raise ValueError(
            "Continuation requires the original parameters and new moments"
        )
    return net, op


def trial(source, planes):
    clock = c.start()
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    files, old = check_inputs(source, planes)
    base = dict(initial=old["terminal"], parameters=old["parameters"])
    assert base["parameters"] == 6225920
    gpu = {}
    passes = {}
    with device.open_reader(gpu) as trunk:
        for arm in prepare.ARMS:
            with prepare.Data(planes, arm) as cache:
                rows = cache.turns
                plan, info = order.schedule(rows)

                def size(g):
                    return len(g) * max(learn.size(rows[i]) for i in g)

                # A single stop has no later word to perturb for the causality check.
                controls = [
                    max(
                        (
                            g
                            for step in plan
                            for g in step
                            if bool(rows[g[0]]["count"]) == local
                            and any(len(rows[i]["y"]) > 1 for i in g)
                        ),
                        key=size,
                    )
                    for local in (False, True)
                ]
                largest = max(plan, key=lambda step: sum(map(size, step)))
                net, op = setup(trunk, base)
                parity = [parent.equivalent(trunk, cache, net, g) for g in controls]
                discard = learn.update(trunk, net, op, cache, largest, 1)
                assert learn.parent.digest(net.state_dict()) != base["initial"]
                assert all(
                    s["exp_avg"].dtype == torch.float32 for s in op.state.values()
                )
                passes[arm] = dict(order=info, trial=discard, checks=parity)
                del net, op
        setup(trunk, base)
    assert gpu["base"] == old["gpu"]["base"]
    for k in ("steps", "assignments", "photographed", "prior"):
        assert passes["whole"]["order"][k] == passes["remove"]["order"][k]
    assert passes["whole"]["order"]["total"] > passes["remove"]["order"]["total"]
    c.verify(files)
    report = dict(
        **base,
        bindings=files,
        parent=source,
        planes=planes,
        arms=passes,
        gpu=gpu,
        cost=c.cost(clock),
    )
    print("verified", c.save(TRIAL, report), gpu["allocated_peak"], flush=True)


def run(arm, pin):
    clock = c.start()
    out, log, weight, progress = locations(arm)
    for file in (out, log, weight):
        if file.exists():
            raise FileExistsError(file)
    spec = c.read(TRIAL, pin)
    files, old = check_inputs(spec["parent"], spec["planes"])
    assert files == spec["bindings"] and spec["initial"] == old["terminal"]
    stamp = c.digest(pin + "/" + arm)
    gpu = {}
    with prepare.Data(spec["planes"], arm) as cache:
        plan, info = order.schedule(cache.turns)
        assert spec["arms"][arm]["order"] == info
        with device.open_reader(gpu) as trunk:
            net, op = setup(trunk, spec)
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
                        round(r["title"]["ce"], 6),
                        round(r["page"]["ce"], 6),
                        round(r["norm"], 5),
                        round(device.tick() - now, 2),
                        torch.cuda.max_memory_allocated(),
                        flush=True,
                    )
                if i % restart.BEAT == 0:
                    attempts[-1].update(through=i, cost=c.cost(clock))
                    restart.checkpoint(net, op, rows, attempts, progress, stamp)
            elapsed = device.tick() - now
            parent.audit(rows, plan, cache.turns)
            assert not net.in_use and not any(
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
    digest = learn.parent.digest(state)
    if digest == spec["initial"]:
        raise ValueError("No learning")
    c.verify(files)
    ledger = c.rows(log, rows)
    assert list(c.consume(log, ledger)) == rows
    saved = c.install(
        weight, lambda stream: stream.write(save(dict(sorted(state.items()))))
    )
    assert learn.parent.digest(load_file(c.check(weight, saved))) == digest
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
    assert result["terminal"] == learn.parent.digest(
        load_file(c.check(weight, result["weights"]))
    )
    assert len(list(c.consume(log, result["updates"]))) == learn.STEPS
    return result


if __name__ == "__main__":
    if sys.argv[1] == "trial":
        trial(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
