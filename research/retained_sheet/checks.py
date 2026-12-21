"""Check a fixed local intervention on a separate set of DocVQA documents."""

from __future__ import annotations

import sys

import numpy as np

from equisymbol.visual_dialogue import site_estimator as policy, site_budget
from research.reading_field.observations import target as box_area
from . import study as s, record, teacher
from .study import c, d

LOG = s.A / "checks.jsonl.gz"


def local(measures, keep):
    a = measures.astype(np.float64)
    if a.shape[1] != 2 or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("Bad teacher measures")
    a /= a.sum(0, keepdims=True)
    visible = np.zeros(len(a), bool)
    visible[list(keep)] = True
    visible[-1] = True
    reserve = float(a[visible, 1].sum())
    if reserve <= 0:
        raise ArithmeticError("No retained mass")
    return dict(ratio=float(a[~visible, 0].sum() / reserve), reserve=reserve)


def decisions(measures, check, plans, area):
    # An oracle for the fixed, question-specific bound. No answer scores.
    if not np.isclose(area.sum(), 1, atol=1.0e-5):
        raise ValueError("Incorrect answer area")
    record = {}
    main = plans["response"]
    k = len(main.keep)
    n = len(measures) - 1
    b, m = measures.T
    oracle = site_budget.minimum(b, m, k)
    site_budget.certificate(b, m, oracle)
    compare = local(measures, oracle.keep)
    if abs(oracle.risk - compare["ratio"]) > 1.0e-10:
        raise ArithmeticError("Oracle sum disagrees")
    for mode, plan in plans.items():
        if len(plan.keep) != k:
            raise ValueError("Unequal budgets")
        t = local(measures, plan.keep)
        gap = t["ratio"] - oracle.risk
        if gap < -1.0e-10:
            raise ArithmeticError("Apparent improvement over exact optimum")
        record[mode] = dict(**t, area=float(area[list(plan.keep)].sum()), gap=gap)
    actual = record["response"]
    reserved = abs(actual["reserve"] - check["retained"])
    err = check["observed"] - actual["ratio"]
    if reserved > s.TOL or err > s.TOL:
        raise ArithmeticError("Direct intervention violated its bound")
    risk = main.choice.risk
    db = site_budget.variation(main.prediction[:, 0], b)
    dm = site_budget.variation(main.prediction[:, 1], m)
    regret = 2 * (db + risk * dm) / min(actual["reserve"], compare["reserve"])
    if actual["gap"] > regret + s.TOL:
        raise ArithmeticError("Regret certificate violated")
    return dict(
        sites=n,
        kept=k,
        arms=record,
        response_tv=db,
        mass_tv=dm,
        observed=check["observed"],
        discrepancy=reserved,
        bound_slack=-err,
        oracle=oracle.risk,
        oracle_area=float(area[list(oracle.keep)].sum()),
        prediction=risk,
        response_gap=actual["gap"],
        regret_bound=regret,
        exchanges=len(set(main.keep) - set(plans["mass"].keep)),
        steps=main.choice.rounds,
        oracle_steps=oracle.rounds,
    )


def summary(results):
    def describe(vector):
        return dict(
            mean=float(np.mean(vector)),
            max=float(np.max(vector)),
            min=float(np.min(vector)),
            median=float(np.median(vector)),
        )

    scalar = {
        k: describe([x[k] for x in results])
        for k in results[0]
        if k not in ("arms", "ordinal")
    }
    arms = {
        mode: {
            key: describe([x["arms"][mode][key] for x in results])
            for key in ("ratio", "reserve", "area", "gap")
        }
        for mode in policy.THIN
    }
    return dict(
        n=len(results),
        same_as_mass=sum(x["exchanges"] == 0 for x in results),
        arms=arms,
        **scalar,
    )


def main(pin):
    stage = "checks"
    tick = s.start(stage, True)
    fit, files = s.load("fit", pin)
    files |= s.code("checks")
    assert fit["steps"] == s.STEPS
    stats = []
    gpu = {}
    with d.restore("8b", gpu) as (net, proc):
        model = policy.load(s.STATE, fit["weights"], net.device)

        def decide(visible, shape):
            pred = model.estimate(visible, shape)
            return {
                mode: policy.choose(mode, shape, image=image, prediction=pred)
                for mode in policy.THIN
            }

        for i, (rec, row, image) in enumerate(s.images(fit["selection"], "check")):
            q = record.target(proc, image, row)
            detail = teacher.teach(net, q, plan=decide)
            # Use the original alignment only to evaluate the fixed plans.
            area = (
                box_area(detail.layout, row["boxes"], image.size)
                .ravel()
                .astype(np.float64)
            )
            item = decisions(
                detail.measures.numpy(), detail.check, detail.selection, area
            )
            stats.append(dict(ordinal=rec["ordinal"], **item))
            if i % 32 == 0:
                print(
                    "local interventions",
                    i + 1,
                    round(c.cost(tick)["wall_s"], 2),
                    flush=True,
                )
            del detail, q
    stats.sort(key=lambda r: r["ordinal"])
    assert [x["ordinal"] for x in stats] == list(range(s.N, s.N + s.CHECK))
    digest = c.rows(LOG, stats)
    s.publish(
        stage,
        tick,
        files | c.pins([LOG]),
        fit=pin,
        weights=fit["weights"],
        gpu=gpu,
        rows=digest,
        tolerance=s.TOL,
        summary=summary(stats),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
