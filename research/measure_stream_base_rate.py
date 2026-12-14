"""Separate frequency matching from any ability to interpret an individual shape."""

from __future__ import annotations
from hashlib import sha256
import sys
from time import perf_counter
import numpy as np

from research import reserve_stream_frequency_code as source
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write

PIN = "04c536874894d9f3165035bf35e0be40f1ba25841f6bd4bb6388a585676b070c"
PROTOCOL = "e91396abb8689f5119c7e7073fb3aec80647a7e2732ea6e6b82d5a532abc1ed2"
PROOF = "266151125f25bdaa42076cf5835549dfd4a1da166568d8a7387509bd39fe2552"
OUT = source.PUB / "rate.json"
LIMIT = 2048


def divergence(p, q):
    assert p.shape == q.shape and (p > 0).all() and (q > 0).all()
    assert max(abs(p.sum() - 1), abs(q.sum() - 1)) < 2e-11
    v = float((p * np.log2(p / q)).sum())
    assert np.isfinite(v) and v >= -2e-11
    return v


def fit(p, symbols, width=223):
    keys = np.ascontiguousarray(symbols.T)
    log = np.zeros((4, width), np.float64)
    assert keys.shape == (4, len(p))

    def hist(label, v):
        return np.bincount(label, v, minlength=width)

    target = [hist(k, p) for k in keys]
    q = np.full(len(p), 1.0 / len(p))
    last = divergence(p, q)
    for steps in range(1, LIMIT + 1):
        for d, key in enumerate(keys):
            desired = target[d]
            weight = np.divide(desired, hist(key, q), out=np.ones(width), where=desired > 0)
            q *= weight[key]
            log[d] += np.log2(weight)
        err = max(float(np.max(np.abs(hist(k, q) - v))) for k, v in zip(keys, target, strict=True))
        this = divergence(p, q)
        assert this <= last + 2e-11
        last = this
        if err < 1e-11:
            break
    restored = np.zeros(len(p))
    for d, key in enumerate(keys):
        restored += log[d, key]
    restored -= np.log2(len(p))
    drift = float(np.max(np.abs(np.log2(q) - restored)))
    assert drift < 1e-8 and abs(q.sum() - 1) < 1e-12
    return q, dict(
        excess_bits=this,
        sweeps=steps,
        residual=err,
        converged=err < 1e-11,
        max_log2_drift=drift,
        law_sha=sha256(np.ascontiguousarray(q, dtype="<f8")).hexdigest(),
    )


def allocate(p, q, own):
    # Keep the relative scores on the rest; allocate the true mass to each direct image.
    x = np.asarray(own, dtype=bool)
    assert x.any() and not x.all()
    r = p[~x].sum()
    s = q[~x].sum()
    policy = np.where(x, p, q * r / s)
    lost = divergence(p, policy)
    achieved = divergence(p, q) - lost
    gain = divergence(np.r_[p[x], r], np.r_[q[x], s])
    assert abs(achieved - gain) < 2e-11 and abs(lost - r * divergence(p[~x] / r, q[~x] / s)) < 2e-11
    logits = np.log2(q)
    logits[x] = np.log2(p[x]) + np.log2(s) - np.log2(r)
    weights = 2.0**logits
    assert abs((weights / weights.sum()) - policy).max() < 3e-14
    return dict(
        direct_mass=float(1 - r), earlier_mass=float(1 - s), coarse_gain=gain, after_allocation=lost
    )


def run(plan):
    begin = perf_counter()
    c = cpu()
    assert __debug__ and plan == PROTOCOL == sha(source.PUB / "rate.md") and not OUT.exists()
    assert PROOF == sha("evidence/stream-v1/theory/allocation.json")
    trial = source.signed(PIN)
    # Compare a frequent class at exactly the correct mass with a smaller class
    # whose odds are badly underestimated.
    p = np.array([0.7, 0.2, 0.1])
    q = np.array([0.7, 0.01, 0.29])
    gains = [allocate(p, q, np.arange(len(p)) == i)["coarse_gain"] for i in range(3)]
    assert abs(gains[0]) < 1e-14 < gains[1]
    counts = np.fromfile(source.TABLE, dtype="<u8").astype(np.float64)
    assert len(counts) == 48348 and int(counts.sum()) == 43878584
    p = counts + 0.5
    p /= p.sum()
    a, b = divmod(np.arange(len(p)), 223)
    coords = np.stack((a, b, (a + b) % 223, (a + 2 * b) % 223), axis=1)
    full, report = fit(p, coords)
    results = {}
    for tag in ("frequent", "random"):
        direct = np.zeros(len(p), dtype=bool)
        direct[trial["assigned"][tag]] = True
        assert direct.sum() == 2048
        left = ~direct
        effect = allocate(p, full, direct)
        mass = p[left].sum()
        tail, note = fit(p[left] / mass, coords[left])
        policy = p.copy()
        policy[left] = tail * mass
        result = divergence(p, policy)
        assert abs(result - note["excess_bits"] * mass) < 1e-11
        results[tag] = dict(
            **effect,
            empirical=float(counts[direct].sum() / counts.sum()),
            tail_fit=note,
            full_excess=result,
            tail_adjust_gain=effect["after_allocation"] - result,
        )
        print(tag, results[tag], flush=True)
    clock = receipt(c, begin)
    assert clock["seconds"] < 300 and not clock["swap_bytes"] and clock["peak_bytes"] <= 3 * 2**30
    write(
        OUT,
        dict(
            plan=plan,
            histogram=trial["histogram"],
            reservation=PIN,
            proof=PROOF,
            program=sha("research/measure_stream_base_rate.py"),
            classes=len(p),
            zero_counts=int((counts == 0).sum()),
            events=int(counts.sum()),
            counterexample=gains,
            entropy=float(-(p * np.log2(p)).sum()),
            uniform_excess=divergence(p, np.full(len(p), 1.0 / len(p))),
            shared=report,
            allocation=results,
            cost=clock,
        ),
    )
    print(sha(OUT), report, clock, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
