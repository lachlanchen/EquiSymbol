"""Check both derivatives on a full authentic update. Discard all changes."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import torch
from safetensors.torch import save
from equisymbol.visual_dialogue import reading_gain as g, reading_rotation as r
from research.ink_prediction import study as old, learner as l
from research.reading_field import study as d
from research.reading_gain import optimise as o, trial as gt
from research.visual_dialogue import learn, prepare
from . import study as s


def fresh(arm, device):
    delta = r.Rotation(arm).to(device)
    op = torch.optim.AdamW(
        delta.parameters(),
        lr=o.rate(1),
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    return delta, op


def tangent(arm, z, x, dy):
    """Independent first variation at the identity, using only x and dL/dy."""
    x = x.reshape(-1, x.shape[-1]).double()
    dy = dy.reshape_as(x).double()
    if arm == "plane":
        u = z[0].double()
        u /= u.norm()
        dw = (dy.T @ (x @ u) - x.T @ (dy @ u)) * 2**0.5
        return torch.stack((torch.zeros_like(dw), dw))
    if arm != "tile":
        raise ValueError(arm)
    t = x.reshape(len(x), -1, 16)
    d = dy.reshape_as(t)
    out = []
    for b in range(4):
        mask = 1 << b
        i = [j for j in range(16) if not (j & mask)]
        j = [k + mask for k in i]
        out.append((t[:, :, i] * d[:, :, j] - t[:, :, j] * d[:, :, i]).sum(0))
    return torch.stack(out)


def check_clean(net, origin):
    sites = g.layers(net.model)
    if (
        any(k._forward_hooks for k in sites.values())
        or any(p.requires_grad or p.grad is not None for p in net.parameters())
        or g.identity(g.snapshot(net.model)) != origin
    ):
        raise RuntimeError("The frozen reader was altered")


def exercise(net, arm, origin, batches, levels, unadapted):
    gpu = net.lm_head.weight.device
    delta, op = fresh(arm, gpu)
    initial = learn.digest(delta.state_dict())
    with delta.apply_to(net.model):
        assert torch.equal(gt.first_states(net, batches), unadapted)
    exact = torch.zeros_like(delta.vectors, dtype=torch.float64)
    used = {k: 0 for k in g.layers(net.model)}

    def observe(i, key, x, y):
        clean = x.detach()

        def incoming(dy):
            used[key] += 1
            with torch.no_grad():
                exact[i].add_(tangent(arm, delta.vectors[i], clean, dy))

        y.register_hook(incoming)

    op.zero_grad(set_to_none=True)
    result = o.credit(
        net,
        delta.apply_to(net.model, accumulate=True, observe=observe),
        batches,
        levels,
    )
    assert all(v == len(batches) for v in used.values())
    errors = (delta.vectors.grad.double() - exact).flatten(1).norm(
        dim=1
    ) / exact.flatten(1).norm(dim=1)
    if not (errors < 1e-4).all():
        raise ArithmeticError(errors.tolist())
    step = o.update(op, delta, 1, result)
    after = learn.digest(delta.state_dict())
    assert after != initial
    with delta.apply_to(net.model):
        expect = gt.first_states(net, batches)
    with TemporaryDirectory(dir=s.W) as tmp:
        f = Path(tmp) / "probe.safetensors"
        raw = save({k: v.detach().cpu() for k, v in delta.state_dict().items()})
        f.write_bytes(raw)
        restored = r.read(arm, file=f, digest=sha256(raw).hexdigest())
        assert learn.digest(restored.state_dict()) == after
        with r.install(net.model, restored, origin=origin):
            assert torch.equal(expect, gt.first_states(net, batches))
    assert torch.equal(gt.first_states(net, batches), unadapted)
    check_clean(net, origin)
    changed = int((expect != unadapted).sum())
    assert changed > 0
    return dict(
        arm=arm,
        initial=initial,
        optimiser_step=after,
        first=step,
        counts=used,
        relative_error=errors.tolist(),
        changed=changed,
        positions=len(expect),
        restored=True,
        identity=True,
        discarded=True,
    )


def main(prefix, full):
    t = s.begin("trial", True)
    spec = old.read("prefix", prefix)
    previous = old.read("preflight", spec["preflight"])
    control = old.read("fit-ink", full)
    assert previous["passed"] and control["prefix"] == prefix
    assert control["trainable"] == 148 * r.COUNT
    bound = spec["bindings"] | s.bind(
        old.path("prefix"),
        old.path("preflight"),
        old.path("fit-ink"),
        s.R / "trial.py",
        s.gain.R / "trial.py",
    )
    gpu = {}
    checks = {}
    with prepare.Planes("fit", old.FIT) as cache, d.restore(old.FOLDER, gpu) as (
        net,
        proc,
    ):
        prepare.address(proc)
        total = sum(p.numel() for p in net.parameters())
        resident = l.suffix_only(net)
        dev = net.lm_head.weight.device
        levels = l.hierarchy("ink", dev)
        assert l.describe(levels) == previous["groups"]["ink"] == control["groups"]
        origin = g.identity(g.snapshot(net.model))
        data = list(o.first(spec, cache.turns, dev))
        base = gt.first_states(net, data)
        for arm in r.ARMS:
            checks[arm] = exercise(net, arm, origin, data, levels, base)
            print(
                arm,
                max(checks[arm]["relative_error"]),
                checks[arm]["changed"],
                flush=True,
            )
        check_clean(net, origin)
    s.publish(
        "trial",
        t,
        bound,
        checks=checks,
        resident=resident,
        base=origin,
        total=total,
        prefix=prefix,
        full=full,
        preflight=spec["preflight"],
        gpu=gpu,
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
