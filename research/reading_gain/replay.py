"""Measure each matrix before any question is scored. No SVD is required."""

import math
import sys
import torch
from safetensors.torch import load_file
from equisymbol.visual_dialogue import reading_gain as g
from research.ink_prediction import study as old, learner as l, fit as prior
from research.visual_dialogue import common as c, prepare, learn
from research.reading_field import study as d
from . import study as s, optimise as o, trial


def matrices(layer, key):
    if key == "input_layernorm":
        a = layer.self_attn
        return [a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]
    if key != "post_attention_layernorm":
        raise KeyError(key)
    return [layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight]


@torch.no_grad()
def operator(blocks, delta):
    gram = delta.new_zeros(len(delta), len(delta), dtype=torch.float64)
    energy = delta.new_zeros((), dtype=torch.float64)
    count = 0
    for w in blocks:
        if w.shape[1] != len(delta):
            raise ValueError("Invalid gain alignment")
        for part in w.split(2048):
            b = part.double() * delta.double()
            gram.addmm_(b.T, b)
            energy += torch.square(b).sum()
            count += len(b)
    total = energy.item()
    trace = gram.trace().item()
    h = gram.square().sum().item()
    if not (math.isfinite(h) and abs(total - trace) <= 1e-11 * trace and trace >= 0):
        raise ArithmeticError("Nonfinite or inconsistent energy")
    if h == 0:
        assert trace == 0
        return dict(
            outputs=count, energy=0.0, direct=0.0, h=0.0, participation=None, bounds={}
        )
    ratio = trace**2 / h
    assert 1 - 1e-8 <= ratio <= min(count, len(delta)) + 1e-8
    return dict(
        outputs=count,
        energy=trace,
        direct=total,
        h=h,
        participation=ratio,
        bounds={str(r): max(0.0, 1.0 - math.sqrt(r / ratio)) for r in (14, 32, 64)},
    )


@torch.no_grad()
def compare(base, parameter, live):
    # Reconstruct the real law in binary64 independently of the stored multiplier.
    z = parameter.double()
    a = base.double()
    b = live.to(a)
    u = torch.tanh(10.0 * z)
    e = (a @ a).item()
    m = float((a.square() @ u) / e)
    gain = 1 + (u - m) / 10
    unrounded = a * gain
    d = unrounded - a
    diff = b - a
    errors = b - unrounded
    rho = float(gain.min()), float(gain.max())
    cos = float((a @ d) / e)
    ratio = float((unrounded @ unrounded) / e)
    assert abs(cos) < 1e-12 and 1.0 - 1e-12 <= ratio <= 1.01 + 1e-12
    assert rho[0] >= 0.8 - 1e-12 and rho[1] <= 1.2 + 1e-12
    nonzero = a != 0
    assert torch.equal(a.sign(), b.sign())
    upper = float((errors[nonzero] / unrounded[nonzero]).abs().max())
    if upper > 1.0 / 256 + 2e-6:
        raise ArithmeticError("Unexpected storage error")
    return dict(
        base_energy=e,
        zeros=int((~nonzero).sum()),
        real_ratio=ratio,
        real_component=cos,
        min_factor=rho[0],
        max_factor=rho[1],
        stored_ratio=float((b @ b) / e),
        stored_component=float((a @ diff) / e),
        max_fraction=float((diff[nonzero] / a[nonzero]).abs().max()),
        relative_storage_error=upper,
        changed=int((b != a).sum()),
    )


@torch.no_grad()
def check(model, gain, final):
    original = g.snapshot(model)
    g.valid(final)
    info = {}
    for name, i, key in g.address():
        a = original[name]
        b = final[name].to(a)
        metrics = compare(a, gain.drive[name].z, b)
        mats = matrices(model.language_model.layers[i], key)
        info[name] = dict(**metrics, **operator(mats, b.double() - a.double()))
        print(name, metrics["changed"], info[name]["participation"], flush=True)
    return info


@torch.no_grad()
def verify(net, turns, prefix, fitted):
    gpu = net.lm_head.weight.device
    l.suffix_only(net)
    base = g.identity(g.snapshot(net.model))
    assert base == fitted["base"]
    gain = g.Gain().to(gpu)
    gain.load_state_dict(
        load_file(c.check(s.PRIVATE, fitted["coordinates"])), strict=True
    )
    final = g.read(digest=fitted["weights"])
    assert g.identity(final) == fitted["terminal"] == g.identity(gain.freeze(net.model))
    info = check(net.model, gain, final)
    orig = trial.first_states(net, o.first(prefix, turns, gpu))
    with gain.apply_to(net.model):
        training = trial.first_states(net, o.first(prefix, turns, gpu))
    with g.install(net.model, final, origin=base):
        native = trial.first_states(net, o.first(prefix, turns, gpu))
    restored = trial.first_states(net, o.first(prefix, turns, gpu))
    assert torch.equal(native, training) and torch.equal(orig, restored)
    assert not torch.equal(orig, native) and torch.isfinite(native).all()
    assert g.identity(g.snapshot(net.model)) == base
    return dict(
        operators=info,
        positions=len(orig),
        exact=True,
        differing_states=int((orig != native).any(-1).sum()),
        restored=True,
        source_checked=learn.EFFECTIVE,
    )


def main(pin):
    start = s.begin("replay", True)
    fitted = s.read("fit", pin)
    prefix = old.read("prefix", fitted["prefix"])
    bindings = fitted["bindings"] | s.bind(
        s.path("fit"), s.R / "replay.py", s.FILE, s.LEDGER
    )
    rows = list(c.consume(s.LEDGER, fitted["ledger"]))
    assert prior.summarize(rows) == fitted["totals"]
    meta = {}
    with prepare.Planes("fit", old.FIT) as cache:
        o.check_updates(rows, learn.plan(cache.turns), cache.turns)
        with d.restore(old.FOLDER, meta) as (net, proc):
            prepare.address(proc)
            record = verify(net, cache.turns, prefix, fitted)
    s.publish(
        "replay",
        start,
        bindings,
        gpu=meta,
        fit=pin,
        preflight=fitted["preflight"],
        passed=True,
        **record,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
