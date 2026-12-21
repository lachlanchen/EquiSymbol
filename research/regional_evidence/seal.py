"""Verify all surfaces and ratio choices before joining any outcomes."""

from collections import Counter
import sys
import numpy as np
from equisymbol.visual_dialogue import regional_evidence as e, answer_region as r
from research.answer_region import seal as previous
from research.visual_dialogue import common as c
from . import study as s, emit


def read(pin):
    release = s.read("emit", pin)
    n = s.VALID * 3
    if (
        release["observations"] != s.OUTPUT
        or release["calls"] != n
        or release["photos"] != s.VALID
        or release["masks"] != n * len(e.VARIANTS)
    ):
        raise ValueError("Only the complete archive can be closed")
    c.check(s.W / emit.LEDGER, release["ledger"])
    return release


def value(p, m, bits):
    y, z = m * p, m * (1 - p)
    u = float(y.sum() + z[bits].sum())
    return float(y[bits].sum() / u) if u else 0.0


def by_order(p, m, bits):
    """Every optimal ratio has a representative sorted by local occupancy."""
    if m.shape != p.shape or not np.all((p >= 0) & (p <= 1) & (m > 0)):
        raise ValueError("Bad probability or area")
    idx = np.argsort(-p.ravel(), kind="stable")
    t = p.ravel()[idx]
    size = m.ravel()[idx]
    a = np.cumsum(t * size)
    d = a[-1] + np.cumsum((1.0 - t) * size)
    oracle = float(np.max(np.divide(a, d, out=np.zeros_like(a), where=d > 0)))
    if not bool(a[-1]) and bits.any():
        raise ArithmeticError("All-zero convention")
    err = abs(value(p, m, bits) - oracle)
    if err > 1e-12:
        raise ArithmeticError("Suboptimal ratio")
    return err


def inspect(item, hw, mask, net, old):
    if set(item["masks"]) != set(e.VARIANTS) or set(item["logits"]) != set(e.MODES):
        raise ValueError("Missing or unexpected head")
    mass = e.geometry(item["size"], hw)
    for mode in e.MODES:
        if item["logits"][mode] != emit.hexdata(net[mode], "<f4"):
            raise ValueError("Logit drift")
        if not np.array_equal(mask[mode], net[mode] >= 0):
            raise ValueError("Half cut drift")
    if item["after"] != emit.hexdata(old, "<f8"):
        raise ValueError("After probability changed")
    worst = by_order(old, mass, mask["after_ratio"])
    for mode in ("pooled", "relative"):
        v = net[mode + "_area"].astype(np.float64)
        p = np.exp(-np.logaddexp(0.0, -v))
        worst = max(worst, by_order(p, mass, mask[mode + "_ratio"]))
    return worst


def main(pin):
    begin = s.start("seal")
    release = read(pin)
    models = s.trained(release["fit"], True)
    closed, inputs, weights = emit.archive()
    bound = s.bind("seal", s.path("emit"), s.path("fit"), s.R / "emit.py")
    traces = c.consume(s.W / emit.LEDGER, release["ledger"])
    counts = Counter()
    peak = 0.0
    for item, (i, src, phase, row, obs) in zip(
        traces, emit.recordings(closed, inputs), strict=True
    ):
        hw = tuple(src["grid"])
        if (
            item["ordinal"] != i
            or item["view"] != phase
            or item["size"] != src["size"]
            or item["grid"] != src["grid"]
            or item["image"] != src["rgb"]
            or any(item[k] != row[k] for k in ("observation", "packet", "question"))
        ):
            raise ValueError("Different input, packet or order")
        prepared = e.prepare(obs, hw)
        net = {m: e.logit(model, prepared, hw) for m, model in models.items()}
        after = r.solve(obs, hw, weights["after"], "after").probability
        masks = {m: previous.unpack(info, hw) for m, info in item["masks"].items()}
        peak = max(peak, inspect(item, hw, masks, net, after))
        for mode in ("after", "paired"):
            if not np.array_equal(
                previous.unpack(row["regions"][mode], hw), masks[mode]
            ):
                raise ValueError("Old mask changed")
        counts.update(
            views=1, estimates=len(net), sites=hw[0] * hw[1], masks=len(masks), ratio=3
        )
        if counts["views"] % 768 == 0:
            print("checked", counts["views"], flush=True)
    if counts["views"] != release["calls"] or counts["masks"] != release["masks"]:
        raise ValueError("Incomplete archive")
    s.release(
        "seal",
        begin,
        bound,
        verified=dict(counts),
        passed=True,
        peak_ratio_error=peak,
        emit=pin,
        fit=release["fit"],
        ledger=release["ledger"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
