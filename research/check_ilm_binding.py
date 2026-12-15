"""Exact enumeration of tuple laws and linear-workspace stress check on CPU."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from hashlib import sha256
from itertools import product
from time import perf_counter
import json
import os
import statistics
import sys
import torch

from radial.ilm import binding
from radial.ilm.binding import Binding
from research.check_ilm_paper import resources

HERE = Path("evidence/stream-v1/ilm/binding")
SEED = 604212


def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def brute_force(x, g, factor, observed):
    """No reductions by group. Materialize every joint address for a tiny field."""
    b, q, k, a = x.shape
    n = g.size(-1)
    w = (a - 1) // n
    indices = torch.tensor(list(product(range(a), repeat=k)), device=x.device)
    tuples = indices.T[None, None].expand(b, q, -1, -1)
    labels = torch.cat((g.repeat_interleave(w, -1), g.new_full((b, 1), n)), 1)
    groups = labels[:, None, None].expand(-1, q, k, -1).gather(-1, tuples)
    valid = (groups >= 0).all(-2)
    common = (groups == groups[:, :, :1]).all(-2)
    joint = x.gather(-1, tuples).sum(-2) + factor.log()[..., None] * common
    joint = joint.masked_fill(~valid, -torch.inf)
    z = joint.logsumexp(-1)
    posterior = (joint - z[..., None]).exp()
    marg = torch.zeros_like(x).scatter_add_(-1, tuples, posterior.unsqueeze(2).expand_as(tuples))
    maximum, which = joint.max(-1)
    winners = indices[which]
    known = observed.masked_fill(observed == -2, a - 1)[..., None]
    event = ((known == -1) | (known == tuples)).all(-2)
    conditional = joint.masked_fill(~event, -torch.inf).logsumexp(-1) - z
    return dict(
        z=z,
        marginals=marg,
        choice=winners.masked_fill(winners == a - 1, -2),
        maximum=maximum,
        conditional=conditional,
        loss=-conditional.sum() / (observed != -1).sum().clamp_min(1),
    ), indices.size(0)


def check_trial(x, g, f, t):
    source = x.detach().requires_grad_(True)
    gold, n = brute_force(source, g, f, t)
    trial = x.detach().clone().requires_grad_(True)
    net = Binding(trial, g, f)
    pick = net.best()
    got = dict(
        z=net.log_partition(),
        marginals=net.marginals(),
        choice=pick.positions,
        maximum=pick.log_weight,
        conditional=net.log_prob(t),
        loss=net.loss(t),
    )
    for name in ("z", "conditional", "loss"):
        for v, leaf in ((gold, source), (got, trial)):
            v["gradient_" + name] = torch.autograd.grad(v[name].sum(), leaf, retain_graph=True)[0]
    assert torch.equal(gold["choice"], got["choice"]), (x, g, f, gold["choice"], got["choice"])
    err = {}
    for key in gold:
        if key == "choice":
            continue
        d = (got[key] - gold[key]).abs().detach().max().item()
        assert d < 1.0e-10, (key, d)
        err[key] = d
    err["gradient_identity"] = (got["gradient_z"] - got["marginals"]).abs().detach().max().item()
    assert err["gradient_identity"] < 1.0e-10
    return err, n * x.size(0) * x.size(1)


def suite(count):
    rng = torch.Generator().manual_seed(SEED)

    def draw(lo, hi, shape=()):
        return torch.randint(lo, hi, shape, generator=rng)

    def size(lo, hi):
        return int(draw(lo, hi))

    stats = Counter()
    errors = Counter()
    for i in range(count):
        b, q, k, n, w = size(1, 3), size(1, 4), size(2, 5), size(1, 5), size(1, 3)
        a = w * n + 1
        g = draw(-1, n, (b, n))
        x = (
            draw(-2, 3, (b, q, k, a)).double()
            if i % 3 == 0
            else torch.randn(b, q, k, a, generator=rng, dtype=torch.float64)
        )
        x[..., :-1].masked_fill_(draw(0, 8, x[..., :-1].shape) == 0, -torch.inf)
        f = draw(1, 8, (b, q)).double()
        if i % 5 == 0:
            f.fill_(1)
        if i % 7 == 0:
            x.zero_()
        labels = draw(-2, a - 1, (b, q, k))
        # Project to finite events without consulting a model.
        invalid = ~x.gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1).isfinite()
        invalid |= g[:, None].expand(-1, q, -1).gather(-1, labels.clamp_min(0) // w) < 0
        labels.masked_fill_(invalid & (labels >= 0), -2)
        if i % 4 == 0:
            labels[..., 0] = -1
        if i % 13 == 0:
            labels.fill_(-1)
        err, tuples = check_trial(x, g, f, labels)
        stats.update(
            calls=1,
            tuples=tuples,
            distributions=b * q,
            unknown=int((labels == -1).sum()),
            ink=int((labels >= 0).sum()),
            refused=int((labels == -2).sum()),
        )
        stats[f"roles{k}"] += 1
        for name, d in err.items():
            errors[name] = max(d, errors[name])
    return dict(totals=stats, drift=errors)


def benchmark():
    r = torch.Generator().manual_seed(SEED + 1)
    rows = []
    for n in (256, 512, 1024, 2048, 4096, 8192):
        x = torch.randn(1, 1, 2, n * 32 + 1, generator=r)
        g = torch.arange(n)[None] // 32
        b = Binding(x, g, n // 32 + 1)

        def grouped():
            return b.best().positions

        def separate():
            return x.argmax(-1)

        samples = {"linked": [], "independent": []}
        for t in range(23):
            for y in ["linked", "independent"] if t % 2 else ["independent", "linked"]:
                fn = grouped if y == "linked" else separate
                start = perf_counter()
                got = fn()
                took = perf_counter() - start
                assert got.shape == (1, 1, 2)
                if t >= 2:
                    samples[y].append(took * 1000)
        z = b.log_partition()
        posterior = b.marginals()
        assert z.isfinite().all() and torch.allclose(
            posterior.sum(-1), torch.ones_like(x[..., 0]), atol=1e-5
        )
        rows.append(
            dict(
                cells=n,
                logits=x.numel(),
                tuples=(n * 32 + 1) ** 2,
                median_ms={k: statistics.median(v) for k, v in samples.items()},
                trials_ms=samples,
            )
        )
    return rows


def extremes():
    rows = []
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        v = torch.tensor(
            [[[[30000.0, -30000.0, -torch.inf], [-30000.0, 30000.0, -torch.inf]]]],
            dtype=dtype,
            requires_grad=True,
        )
        y = Binding(v, torch.tensor([[0, 1]]), 7)
        assert y.best().positions.tolist() == [[[0, 1]]]
        choice = torch.tensor([[[1, 0]]])
        val = y.loss(choice)
        grad = torch.autograd.grad(val, v)[0]
        assert (
            val.isfinite()
            and grad.isfinite().all()
            and torch.equal(y.marginals().sum(-1), v.new_ones((1, 1, 2)))
        )
        rows.append(dict(dtype=str(dtype), nll=val.item(), gradient_max=float(grad.abs().max())))
    return rows


def main(pin):
    t = perf_counter()
    limits = resources()
    assert (
        len(os.sched_getaffinity(0)) == 1
        and not os.getenv("CUDA_VISIBLE_DEVICES")
        and limits["max"] <= 3 << 30
        and limits["swap.max"] == 0
    )
    out = HERE / "proof.json"
    assert not out.exists() and sha(HERE / "plan.md") == pin
    torch.set_num_threads(1)
    ans = dict(
        plan=pin,
        implementation=sha(binding.__file__),
        checker=sha(__file__),
        torch=torch.__version__,
        seed=SEED,
        enumeration=suite(400),
        extremes=extremes(),
        timing=benchmark(),
    )
    duration = perf_counter() - t
    ans["cost"] = dict(seconds=duration, **resources())
    assert duration < 600 and ans["cost"]["swap.peak"] == 0
    out.write_text(json.dumps(ans, indent=2, allow_nan=False) + "\n")
    print(sha(out), ans["enumeration"], duration)


if __name__ == "__main__":
    main(*sys.argv[1:])
