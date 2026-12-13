"""A family-held-out support decision for the fixed visual ranking."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import sys
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp

from radial.stream_sign_confidence import FIT, PRINT, Policy, law, measurements, support
from research import fit_stream_variants as base
from research import grade_stream_variants as old
from research.emit_stream_inline import cpu, receipt
from research.stream_open_sign_data import sha, write, read

ROOT = base.SOURCE / "support"
DESIGN = ROOT / "design.md"
PIN = "1d1bf5f6d0d21cde6c9b68503bbb5c1eb5bbd1099f46794b603f72b9ebd52737"
TRAIN = ROOT / "fit.json"
PRIOR = "87317aaac3afa9de79f008938733ca2e7cf77683afdb66937e47fd6fee541943"
SEALED = "9a1a3e91126245b8cbd4d61bdab62bffc000e21bb0927c043daf319a25a60bf6"
PENALTIES = (0, 1, 4, 16, 64, 256, 1024, 4096)


def dependencies():
    return {
        p: sha(p)
        for p in [
            "radial/stream_variant_reader.py",
            "radial/stream_sign_confidence.py",
            "research/fit_stream_sign_confidence.py",
            "research/grade_stream_variants.py",
        ]
    }


def variables(part):
    assert __debug__ and sha(DESIGN) == PIN
    choice, rule = base.restore(FIT)
    bank = base.original(part)
    counts = support((base.FILES / (choice.mode + ".eqv")).read_bytes())
    assert np.array_equal(counts, np.diff(bank["offsets"]))
    if part == "test":
        assert (
            sha(old.RESULT) == PRIOR
            and sha(old.SEAL) == SEALED
            and sha(old.LOG) == read(old.SEAL)["ledger"]
        )
        raw = dict(np.load(old.LOG))
    else:
        assert part == "dev"
        raw = dict(np.load(base.FILES / "dev.npz"))
    probs = softmax(np.load(base.LOCAL / ("all-" + part + ".npz"))["kind"].astype(float), axis=1)
    k = probs.argmax(1)
    p, eligible = base.decision(raw, rule, len(counts), probs[:, :PRINT].sum(1), k)
    if part == "test":
        assert np.max(abs(raw["p"] - p)) < 1e-12 and np.array_equal(eligible, raw["eligible"])
    slot = raw["slot"]
    n = counts[slot]
    x = measurements(raw["best"], raw["second"], p, probs, n)
    obs = dict(slot=slot, p=p, eligible=eligible, kind=k, count=n)
    return bank, x, obs


def fold(i):
    return int(sha256(f"stage-count/1/{int(i)}".encode()).hexdigest(), 16) % 5


def loss(u, x, y):
    w = u.reshape(x.shape[1], 2)
    z = x @ w
    a = np.column_stack([z, np.zeros(len(z))])
    value = (logsumexp(a, axis=1) - np.sum(z * y, axis=1)).sum() + 2 * np.sum(w[1:] ** 2)
    g = x.T @ (softmax(a, axis=1)[:, :2] - y)
    g[1:] += 4 * w[1:]
    return value, g.reshape(-1)


def learn(x, y):
    m = x.mean(0)
    s = x.std(0).clip(0.01)
    design = np.column_stack([np.ones(len(x)), (x - m) / s])
    fit = minimize(
        loss,
        np.zeros(2 * design.shape[1]),
        args=(design, y),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-14, gtol=1e-7, maxiter=500),
    )
    assert fit.success and np.max(abs(fit.jac)) < 0.005
    beta = fit.x.reshape(-1, 2)
    w = beta[1:] / s[:, None]
    a = np.vstack([beta[0] - m @ w, w])
    assert np.max(np.abs(law(x, a) - law(design[:, 1:], beta))) < 1e-9
    return a, float(np.max(abs(fit.jac)))


def calibrate(p, q, eligible, y, penalties=PENALTIES):
    attempts = []
    eligible = np.flatnonzero(eligible)
    for a in penalties:
        u = p - a * q
        ix = eligible[np.argsort(-u[eligible], kind="stable")]
        n = np.arange(1, len(ix) + 1)
        hits, absent = np.cumsum(y[ix], 0).T
        end = np.r_[u[ix[:-1]] > u[ix[1:]], True] if len(ix) else np.zeros(0, bool)
        good = np.flatnonzero(end & (100 * hits >= 95 * n) & (absent <= 2))
        decision = dict(penalty=a, cutoff=None, correct=0, wrong=0, missing=0)
        if len(good):
            i = good[-1]
            floor = u[ix[i]]
            if i + 1 < len(ix):
                threshold = (floor + u[ix[i + 1]]) / 2
                if threshold <= u[ix[i + 1]]:
                    threshold = floor
            else:
                threshold = floor
            assert int(np.sum(u[ix] >= threshold)) == i + 1
            decision.update(
                cutoff=float(threshold),
                correct=int(hits[i]),
                missing=int(absent[i]),
                wrong=int(n[i] - hits[i]),
            )
        attempts.append(decision)
    chosen = max(attempts, key=lambda d: (d["correct"], -d["missing"], -d["wrong"]))
    return chosen, attempts


def rule(x, obs, y, held):
    estimate = np.zeros_like(y, dtype=float)
    residual = []
    leave_out = []
    for j in range(5):
        mask = held == j
        w, g = learn(x[~mask], y[~mask])
        estimate[mask] = law(x[mask], w)
        residual.append(g)
        leave_out.append(w.tolist())
    best, attempts = calibrate(*estimate.T, obs["eligible"], y)
    w, g = learn(x, y)
    policy = Policy(w.tolist(), best["penalty"], best["cutoff"])
    return dict(
        policy=asdict(policy),
        selected=best,
        trials=attempts,
        features=x.shape[1],
        max_gradient=max(*residual, g),
        omission=leave_out,
    )


def main(pin):
    start = perf_counter()
    job = cpu()
    assert pin == PIN and not TRAIN.exists()
    code = dependencies()
    bank, x, obs = variables("dev")
    labels = base.prior.query_labels("dev", bank)
    y = np.column_stack([obs["slot"] == labels["label"], labels["missing"]]).astype(np.int32)
    assert x.shape == (13707, 19) and int(y[:, 0].sum()) == 10616
    held = np.array([fold(i) for i in labels["identity"]])
    plain = calibrate(obs["p"], np.zeros(len(x)), obs["eligible"], y, (0,))[0]
    rules = dict(
        scalar=dict(selected=plain), small=rule(x[:, :4], obs, y, held), full=rule(x, obs, y, held)
    )
    assert code == dependencies()
    write(
        TRAIN,
        dict(
            design=pin,
            inventory=FIT,
            inputs=base.STATES["dev"],
            models=code,
            draws=len(y),
            fold_sizes=np.bincount(held).tolist(),
            counts=y.sum(0).tolist(),
            rules=rules,
            cpu=receipt(job, start),
        ),
    )
    print([a["selected"] for a in rules.values()], sha(TRAIN))


if __name__ == "__main__":
    main(*sys.argv[1:])
