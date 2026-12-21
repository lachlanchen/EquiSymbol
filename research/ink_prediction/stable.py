"""Evaluate the same supervised inequalities using a direct sum of the tail."""

from __future__ import annotations
from collections import Counter
import sys

import torch
from research.reading_field import study as d
from research.visual_dialogue import common as c, prepare
from . import rivals, study as s
from .rivals import TOL, SEED, TESTS, chosen, other, summary

TRACE = "1107f68ed0bf6c7820573571bc11cafaaea046a886f12e294e5c1b489962f826"


def complement(r, y):
    # The complement can have a much smaller exponent than the target.
    # Remove the target without a floating subtraction, then reduce.
    return r.scatter(1, y[:, None], 0.0).sum(1)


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
    weak = count * (1 - (0.5 + (t * complement(r, y)).sqrt()).sqrt())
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
        | (~torch.isfinite(weak))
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


def main(plan, *weights):
    stage = "rivals"
    begin = s.begin(stage, cuda=True)
    c.check(s.A / "geometry.md", plan)
    trace = s.read("roundoff", TRACE)
    bound = trace["bindings"] | s.bind(
        s.R / "stable.py", s.A / "geometry.md", s.path("roundoff"), s.A / "precision.md"
    )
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
        # Keep the old replay driver and its source pin unchanged, including
        # action alignment. The scoped substitution is private to this CLI.
        original = rivals.tests
        try:
            rivals.tests = tests
            results = rivals.run(net, cache, spec, seals)
        finally:
            rivals.tests = original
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
