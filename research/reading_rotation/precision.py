"""Compare repeated unobserved, observed and streamed first updates."""

import os
import sys
import torch

from . import study as s, trial
from .trial import d, g, gt, learn, l, o, old, prepare, r


def fixed():
    if torch.cuda.is_initialized():
        raise RuntimeError("Numerical mode must be set before CUDA initialization")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)


def raw(net, arm, inputs, levels):
    delta, op = trial.fresh(arm, net.lm_head.weight.device)
    op.zero_grad(set_to_none=True)
    values = o.credit(net, delta.apply_to(net.model, accumulate=True), inputs, levels)
    grad = delta.vectors.grad.detach().clone()
    step = o.update(op, delta, 1, values)
    return (
        {
            "step": step,
            "after": learn.digest(delta.state_dict()),
        },
        grad,
        delta.vectors.detach().clone(),
    )


def drift(a, b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return dict(
        max_abs=float((a - b).abs().max()),
        relative=float((a - b).double().norm() / a.double().norm()),
        changed=int((a != b).sum()),
    )


def main(pin):
    fixed()
    t = s.begin("precision", True)
    probe = s.read("trial", pin)
    spec = old.read("prefix", probe["prefix"])
    bound = probe["bindings"] | s.bind(s.R / "precision.py", s.path("trial"))
    gpu = {}
    checks = {}
    with prepare.Planes("fit", old.FIT) as cache, d.restore(old.FOLDER, gpu) as (
        net,
        proc,
    ):
        prepare.address(proc)
        assert l.suffix_only(net) == probe["resident"]
        device = net.lm_head.weight.device
        levels = l.hierarchy("ink", device)
        origin = g.identity(g.snapshot(net.model))
        assert origin == probe["base"]
        data = list(o.first(spec, cache.turns, device))
        base = gt.first_states(net, data)
        for arm in r.ARMS:
            torch.use_deterministic_algorithms(False)
            a, ag, aw = raw(net, arm, data, levels)
            b, bg, bw = raw(net, arm, data, levels)
            loose = dict(first=a, second=b, gradient=drift(ag, bg), state=drift(aw, bw))
            print(arm, "normal", loose, flush=True)
            torch.use_deterministic_algorithms(True)
            check = trial.exercise(net, arm, origin, data, levels, base)
            x, xg, xw = raw(net, arm, data, levels)
            y, yg, yw = raw(net, arm, o.first(spec, cache.turns, device), levels)
            fixed_case = dict(
                first=x,
                second=y,
                observed=check["optimiser_step"],
                gradient=drift(xg, yg),
                state=drift(xw, yw),
                shift=drift(ag, xg),
            )
            print(arm, "fixed", fixed_case, flush=True)
            assert x == y and x["after"] == check["optimiser_step"]
            assert check["first"] == x["step"]
            assert torch.equal(xg, yg) and torch.equal(xw, yw)
            trial.check_clean(net, origin)
            checks[arm] = dict(**check, normal=loose, fixed=fixed_case)
    s.publish("precision", t, bound, trial=pin, checks=checks, gpu=gpu, passed=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
