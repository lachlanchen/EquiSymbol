"""Verify deployed rotations on the fixed first training cases only."""

import sys

import torch
from equisymbol.visual_dialogue import reading_gain as g, reading_rotation as r
from research.ink_prediction import study as old, learner as l, fit as prior
from research.visual_dialogue import common as c, prepare, learn
from research.reading_field import study as d
from research.reading_gain import trial as gt, optimise as o
from . import study as s, trial


def manual(arm, z, x):
    """Independent binary64 application without compiled low rank or block maps."""
    if arm == "plane":
        a, w = z
        u = a / a.norm()
        v = (w - w.dot(u) * u) / 2**0.5
        p = x @ u
        q = x @ v
        t = v.dot(v)
        A = -2 * (t * p + q) / (1 + t)
        B = 2 * (p - q) / (1 + t)
        return x + A[:, None] * u + B[:, None] * v, (t, u, v, A, B)
    if arm != "tile":
        raise ValueError(arm)
    y = x.reshape(len(x), -1, 16).clone()
    for k in range(4):
        i = [j for j in range(16) if not j & 1 << k]
        j = [a + 2**k for a in i]
        args = 2 * (z[k] / 2).atan()
        c, h = args.cos(), args.sin()
        lo, hi = y[:, :, i], y[:, :, j]
        y[:, :, i], y[:, :, j] = lo * c - hi * h, lo * h + hi * c
    return y.reshape_as(x), None


def count(mask):
    return int(mask.sum())


def diagnostic(arm, z, raw, out, projection):
    """Signed projection margins. Compare rounded outputs too."""
    x = raw.reshape(-1, r.WIDTH)[:64].double()
    obs = out.reshape(-1, r.WIDTH)[: len(x)].double()
    y, details = manual(arm, z.double(), x)
    assert len(projection) % 64 == 0 and projection.shape[1] == r.WIDTH
    b = projection[:: len(projection) // 64].double()
    before = x @ b.T
    after = y @ b.T
    actual = obs @ b.T
    drift = (after - before).abs()
    margin = before.abs()
    roundoff = (actual - after).abs()
    ambient = (y - x).norm(dim=1)[:, None] * b.norm(dim=1)[None]
    tags = {"ambient": ambient}
    if details is not None:
        t, u, v, A, B = details
        assert float(t) > 0
        reduced = (A.square() + t * B.square())[:, None] * (
            t * (b @ u).square() + (b @ v).square()
        )[None]
        projected = (reduced / t).sqrt()
        assert (projected <= ambient + 1e-9).all()
        tags["projected"] = projected
        exact = A[:, None] * (b @ u)[None] + B[:, None] * (b @ v)[None]
        assert ((after - before - exact).abs() < 1e-8).all()
    tests = {}
    for tag, bound in tags.items():
        assert (bound + 1e-8 >= drift).all()
        real = margin > bound
        rounded = margin > bound + roundoff
        assert not bool(
            ((before * after <= 0) & real).any()
            or ((before * actual <= 0) & rounded).any()
        )
        tests[tag] = dict(preserved=count(real), including_roundoff=count(rounded))
    gram = x @ x.T
    n = gram.norm().clamp_min(1e-30)
    err = float((y @ y.T - gram).norm() / n)
    measured = float((obs @ obs.T - gram).norm() / n)
    assert err < 1e-10 and measured < 0.025
    return dict(
        positions=len(x),
        rows=len(b),
        scores=before.numel(),
        nonzero=count(margin > 0),
        real_sign_retained=count(before * after > 0),
        observed_sign_retained=count(before * actual > 0),
        bounds=tests,
        relative_gram_f64=err,
        relative_gram_live=measured,
        max_abs_rounding=float((obs - y).abs().max()),
        max_abs_score_rounding=float(roundoff.max()),
        relative_displacement=float((x - y).norm() / x.norm().clamp_min(1e-30)),
    )


@torch.no_grad()
def replay(net, arm, fit, turns, spec):
    gpu = net.lm_head.weight.device
    assert l.suffix_only(net) == fit["resident_frozen"]
    data = list(o.first(spec, turns, gpu))
    base = gt.first_states(net, data)
    delta = r.read(arm, digest=fit["weights"]).to(gpu)
    assert learn.digest(delta.state_dict()) == fit["terminal"]
    trainable = r.Rotation(arm).to(gpu)
    trainable.load_state_dict(delta.state_dict())
    stats = {}

    def measure(i, key, x, y):
        if key in stats:
            return
        layer = net.model.language_model.layers[i + g.START]
        matrix = (
            layer.mlp.gate_proj if "_post_attention_" in key else layer.self_attn.q_proj
        )
        stats[key] = diagnostic(arm, delta.vectors[i], x, y, matrix.weight)

    with trainable.apply_to(net.model, observe=measure):
        ref = gt.first_states(net, data)
    with r.install(net.model, delta, origin=fit["base"]):
        observed = gt.first_states(net, data)
    assert torch.equal(ref, observed) and not torch.equal(base, observed)
    assert set(stats) == set(g.layers(net.model))
    assert torch.equal(base, gt.first_states(net, data))
    trial.check_clean(net, fit["base"])
    tables = r.factors(arm, delta.vectors)
    return dict(
        sites=stats,
        first_positions=len(ref),
        changed=int((ref != base).sum()),
        first_sha=learn.digest({"selected": ref}),
        exact=True,
        removed=True,
        compiled_scalars=sum(q.numel() for q in tables),
        compiled_bytes=sum(q.numel() * q.element_size() for q in tables),
    )


def main(arm, pin):
    path = s.trained(arm)
    stage = "replay-" + arm
    t = s.begin(stage, True)
    fit = s.read("fit-" + arm, pin)
    assert fit["arm"] == arm
    ledger = s.A / ("fit-" + arm + ".jsonl.gz")
    spec = old.read("prefix", fit["prefix"])
    bound = fit["bindings"] | s.bind(
        s.path("fit-" + arm), s.R / "replay.py", path, ledger
    )
    rows = list(c.consume(ledger, fit["ledger"]))
    assert prior.summarize(rows) == fit["totals"]
    gpu = {}
    with prepare.Planes("fit", old.FIT) as cache:
        o.check_updates(rows, learn.plan(cache.turns), cache.turns)
        with d.restore(old.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            info = replay(net, arm, fit, cache.turns, spec)
    s.publish(
        stage,
        t,
        bound,
        arm=arm,
        fit=pin,
        preflight=fit["preflight"],
        gpu=gpu,
        passed=True,
        **info,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
