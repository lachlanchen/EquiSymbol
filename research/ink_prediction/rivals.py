"""A supervised geometry audit on a fixed fraction of the authenticated training cache."""

from __future__ import annotations
from collections import Counter
from contextlib import nullcontext
from itertools import accumulate
import sys

import numpy as np
import torch

from equisymbol.visual_dialogue import network as n, ink_prediction as k
from research.reading_field import study as d
from research.visual_dialogue import blocks, common as c, prepare
from . import bank, learner as l, study as s, emit

TOL = 1e-10
SEED = 1200513
TESTS = (
    "binary",
    "aggregate",
    "any",
    "last",
    "majority",
    "mode",
    "additional",
    "nonmajority",
    "above_last",
)


def chosen():
    assert blocks.STRIDE == 8
    offsets = np.random.Generator(np.random.PCG64(SEED)).integers(0, 16, size=16)
    return [128 * i + int(x) * 8 for i, x in enumerate(offsets)]


def other(prob, row, at):
    """Largest mass away from the target, including exact ties."""
    values, index = prob.topk(2, dim=1)
    return torch.where(index[:, 0] == at, values[:, 1], values[:, 0])


def tests(q, r, y, tree):
    """Compare with a direct unique mode. Neither the text nor the winning word is needed."""
    if (
        q.dtype != torch.float64
        or r.dtype != q.dtype
        or q.shape != r.shape
        or not len(y)
    ):
        raise ValueError("Require matching binary64 laws")
    row = torch.arange(len(y), device=q.device)
    t = r[row, y]
    z = q[row, y]
    costs = []
    charges = []
    singles = []
    for g in (*tree.groups, None):
        addr = g.key.index_select(0, y) if g is not None else y
        u = g.pool(q) if g is not None else q
        v = g.pool(r) if g is not None else r
        iso = (
            g.sizes[addr] == 1
            if g is not None
            else torch.ones_like(y, dtype=torch.bool)
        )
        d = 1 - (u * v).sqrt_().sum(1)
        rival = other(v, row, addr)
        floor = 1 - (1 - 0.5 * (t.sqrt() - rival.sqrt()).square()).sqrt()
        charges.append(iso * floor)
        costs.append(d)
        singles.append(iso)
    cost = torch.stack(costs, 1)
    charge = torch.stack(charges, 1)
    count = torch.stack(singles, 1).sum(1)
    weak = count * (1 - (0.5 + (t * (1 - t)).sqrt()).sqrt())
    total = cost.sum(1)
    binary = total + TOL < weak
    aggregate = total + TOL < charge.sum(1)
    proof = (cost + TOL / 4) < charge
    one = proof.any(dim=1)
    last = proof[:, -1]
    mode = z > other(q, row, y)
    majority = z > 0.5
    errors = (
        (t < 0.6 - TOL)
        | (t > 1 + TOL)
        | (weak > charge.sum(1) + TOL)
        | (~torch.isfinite(cost).all(1))
        | (~torch.isfinite(charge).all(1))
        | (count != tree.singletons[y])
        | ((cost[:, 1:] + TOL < cost[:, :-1]).any(1))
        | (binary & ~majority)
        | (aggregate & ~one)
        | (one & ~mode)
        | (majority & ~mode)
    )
    if errors.any():
        raise ArithmeticError("Invalid probability certificate")
    return torch.stack(
        [
            binary,
            aggregate,
            one,
            last,
            majority,
            mode,
            aggregate & ~binary,
            one & ~majority,
            one & ~last,
        ],
        dim=1,
    )


def sites(head, features, teacher, y, tree):
    def test(i):
        ix = slice(i, i + l.CHUNK)
        q = l.logits(head, features[ix]).double().softmax(-1)
        r = l.logits(head, teacher[ix]).double().softmax(-1)
        labels = y[ix]
        r.mul_(1 - k.RHO)
        r[torch.arange(len(labels), device=y.device), labels] += k.RHO
        return tests(q, r, labels, tree)

    return torch.cat([test(i) for i in range(0, len(y), l.CHUNK)]).cpu().numpy()


def assertions_per_response(bits, labels):
    ends = list(accumulate(len(a) for a in labels))
    if not all(len(a) > 0 for a in labels) or ends[-1] != len(bits):
        raise ValueError("Response alignment")
    rows = []
    for lo, hi in zip([0, *ends[:-1]], ends, strict=True):
        v = bits[lo:hi]
        full = v.all(0).tolist()
        # Differences on complete answers must be taken after conjunction.
        full[6] = full[1] and not full[0]
        full[7] = full[2] and not full[4]
        full[8] = full[2] and not full[3]
        rows.append(dict(n=hi - lo, counts=v.sum(0).tolist(), whole=full))
    return rows


def summary(rows):
    a = np.asarray([x["counts"] for x in rows], dtype=np.int64).sum(0).tolist()
    b = np.asarray([x["whole"] for x in rows], dtype=np.int64).sum(0).tolist()
    return dict(
        n=len(rows),
        sites=sum(x["n"] for x in rows),
        counts=dict(zip(TESTS, a, strict=True)),
        whole=dict(zip(TESTS, b, strict=True)),
    )


@torch.no_grad()
def run(net, cache, spec, seals):
    gpu = net.lm_head.weight.device
    tree = l.hierarchy("ink", gpu)
    # Capture the states before the lower embedding is released.
    writers = {mode: emit.activate(net, mode, seals.get(mode, {})) for mode in s.ARMS}
    seq, stats = l.order(cache.turns)
    assert stats == spec["order"]
    head = l.classifier(net)
    l.suffix_only(net)
    results = []
    for i in chosen():
        event = spec["blocks"][i // blocks.STRIDE]
        steps = seq[i : i + blocks.STRIDE]
        with blocks.reader(bank.CACHE / blocks.file(i), event["block"], i, steps) as fd:
            for t, step in enumerate(steps, i):
                for j, group in enumerate(step):
                    x, pos, teacher, starts, labels = bank.load(
                        fd, cache.turns, t, j, group, gpu
                    )
                    for arm, delta in writers.items():
                        with delta.apply_to(
                            net.model
                        ) if delta is not None else nullcontext():
                            h = n.complete(net.model, x, pos)
                            top, y, _ = l.select(h, starts, labels)
                            out = sites(head, top, teacher, y, tree)
                            for m, z in zip(
                                group, assertions_per_response(out, labels), strict=True
                            ):
                                results.append(
                                    dict(
                                        arm=arm,
                                        row=m,
                                        task=cache.turns[m]["task"],
                                        step=t,
                                        **z,
                                    )
                                )
                            del top, h
        print("block", i, "completed", len(results), flush=True)
    return results


def main(plan, *weights):
    stage = "rivals"
    begin = s.begin(stage, cuda=True)
    c.check(s.A / "geometry.md", plan)
    bound = s.bind(s.R / "rivals.py", s.A / "geometry.md")
    seals = {
        arm: s.read("fit-" + arm, pin)
        for arm, pin in zip(s.TRAINED, weights, strict=True)
    }
    for k1, pin in zip(s.TRAINED, weights, strict=True):
        bound[str(s.path("fit-" + k1))] = pin
    (prefix,) = {p["prefix"] for p in seals.values()}
    spec = s.read("prefix", prefix)
    bound.update(spec["bindings"])
    gpu = {}
    with prepare.Planes("fit", s.FIT) as cache, d.restore("8b", gpu) as (net, proc):
        prepare.address(proc)
        results = run(net, cache, spec, seals)
    total = {}
    assert len(results) == len(s.ARMS) * 2048
    assert set(Counter(x["row"] for x in results).values()) == {len(s.ARMS)}
    for arm in s.ARMS:
        rows = [r for r in results if r["arm"] == arm]
        assert len(rows) == len({r["row"] for r in rows}) == 2048
        tasks = sorted({r["task"] for r in rows})
        total[arm] = dict(
            **summary(rows),
            tasks={u: summary([r for r in rows if r["task"] == u]) for u in tasks},
        )
    assert len({t["sites"] for t in total.values()}) == 1
    digest = c.rows(s.A / "rivals.jsonl.gz", results)
    s.publish(
        stage,
        begin,
        bound,
        gpu=gpu,
        rows=digest,
        arm=total,
        offsets=chosen(),
        tests=TESTS,
        tolerance=TOL,
        seed=SEED,
        prefix=prefix,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
