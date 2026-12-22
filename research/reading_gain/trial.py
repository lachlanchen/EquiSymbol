"""Differential and restoration checks on the first real training update."""

from contextlib import ExitStack
import sys
import torch
from equisymbol.visual_dialogue import network as n, reading_gain as g
from research.visual_dialogue import learn, prepare
from research.ink_prediction import study as old, learner as l
from research.reading_field import study as device
from . import study as s, optimise as o


@torch.no_grad()
def first_states(net, batches):
    out = []
    for raw, positions, _, starts, labels in batches:
        hidden = n.complete(net.model, raw, positions)
        top, _, _ = l.select(hidden, starts, labels)
        out.append(top)
    return torch.cat(out)


def differentiate(base, incoming):
    # Derivative at z = zero. One input is accumulated per backward call in double.
    h = base.double()
    p = h.square() / h.square().sum()
    t = torch.stack([v.double() for v in incoming]).sum(0) * h
    return t - p * t.sum()


def exercise(net, turns, spec, preflight):
    gpu = net.lm_head.weight.device
    resident = l.suffix_only(net)
    levels = l.hierarchy("ink", gpu)
    assert l.describe(levels) == preflight["groups"]["ink"]
    data = list(o.first(spec, turns, gpu))
    assert sum(len(q) for _, _, _, q, _ in data) == learn.EFFECTIVE
    base = g.snapshot(net.model)
    g.valid(base)
    starting = g.identity(base)
    t, op = o.fresh(gpu)
    initial = learn.digest(t.state_dict())
    absolute = first_states(net, data)
    with t.apply_to(net.model):
        assert torch.equal(absolute, first_states(net, data))
    incoming = {k: [] for k in base}

    def capture(key):
        def observe(module, x, y):
            if y.requires_grad:
                y.register_hook(incoming[key].append)

        return observe

    with ExitStack() as hooks:
        for key, drive in t.drive.items():
            hooks.callback(drive.register_forward_hook(capture(key)).remove)
        op.zero_grad(set_to_none=True)
        result = o.credit(net, t.apply_to(net.model), data, levels)
    errors = {}
    for k, m in t.drive.items():
        if len(incoming[k]) != len(data) or m.z.grad is None:
            raise ArithmeticError("Absent normalization derivative")
        exact = differentiate(base[k], incoming[k])
        rel = float(
            torch.linalg.vector_norm(m.z.grad.double() - exact)
            / torch.linalg.vector_norm(exact)
        )
        if not 0 <= rel < 1e-5:
            raise ArithmeticError((k, rel))
        errors[k] = rel
    step = o.update(op, t, 1, result)
    corrected = t.freeze(net.model)
    assert initial != learn.digest(t.state_dict())
    changed = int((g.stacked(corrected) != g.stacked(base)).sum())
    with t.apply_to(net.model):
        expect = first_states(net, data)
    with g.install(net.model, corrected, origin=starting):
        live = first_states(net, data)
        assert torch.equal(live, expect)
    # The first warmup step can lie in the same bfloat16 rounding cell.
    warm_changed = not torch.equal(absolute, expect)
    trained = learn.digest(t.state_dict())
    # Exercise an observable perturbation even then. This diagnostic is thrown
    # away and is never applied to training or checkpoints.
    stress = 0.01 / o.rate(1)
    with torch.no_grad():
        for param in t.parameters():
            param.mul_(stress)
    perturb = t.freeze(net.model)
    pulse_changed = int((g.stacked(perturb) != g.stacked(base)).sum())
    with t.apply_to(net.model):
        pulse = first_states(net, data)
    with g.install(net.model, perturb, origin=starting):
        assert torch.equal(pulse, first_states(net, data))
    if pulse_changed == 0 or torch.equal(absolute, pulse):
        raise ArithmeticError("No response to a nonzero perturbation")
    assert torch.equal(absolute, first_states(net, data)) and starting == g.identity(
        g.snapshot(net.model)
    )
    assert not any(p.requires_grad or p.grad is not None for p in net.parameters())
    return dict(
        resident=resident,
        initial=initial,
        base=starting,
        updated=g.identity(corrected),
        gradient_relative=errors,
        changed=changed,
        first_states_changed=warm_changed,
        optimiser_step=trained,
        discarded_probe=dict(
            multiplier=stress, changed=pulse_changed, exact_merged=True
        ),
        step=step,
        batches=len(data),
        applications=len(errors) * len(data),
        responses=learn.EFFECTIVE,
        positions=len(absolute),
        exact_before_and_after=True,
        exact_merged=True,
        discarded=True,
    )


def main(prefix, preflight, protocol, proof):
    start = s.begin("trial", True)
    if protocol != s.PROTOCOL or proof != s.PROOF:
        raise ValueError("Registration mismatch")
    spec = old.read("prefix", prefix)
    trial = old.read("preflight", preflight)
    assert spec["preflight"] == preflight and trial["passed"]
    bound = spec["bindings"] | s.bind(
        old.path("prefix"),
        old.path("preflight"),
        s.R / "trial.py",
        s.R / "optimise.py",
        old.R / "learner.py",
        old.R / "bank.py",
    )
    meta = {}
    with prepare.Planes("fit", old.FIT) as cache, device.restore(old.FOLDER, meta) as (
        net,
        proc,
    ):
        prepare.address(proc)
        check = exercise(net, cache.turns, spec, trial)
    s.publish(
        "trial", start, bound, prefix=prefix, preflight=preflight, gpu=meta, **check
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
