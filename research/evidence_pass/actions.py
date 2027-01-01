"""Support policies applied before any reference is read."""

import math

POLICIES = ("support", "logMass", "map", "all", "none")


def actions(row, cut):
    if row["status"] == "unavailable":
        return {k: None for k in POLICIES}
    if row["status"] != "chosen":
        raise ValueError("Unknown reading decision")
    logit = row["support"]
    mass = row["logMass"]
    if not math.isfinite(logit) or not math.isfinite(mass) or mass > 1e-5:
        raise ArithmeticError("Invalid support or interval")
    return dict(
        support=logit >= cut["support"],
        logMass=mass >= cut["logMass"],
        map=logit + mass > 0,
        all=True,
        none=False,
    )
