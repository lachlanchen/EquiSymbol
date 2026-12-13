"""Seal risk decisions, then assess changes in identified drawings by character."""

from __future__ import annotations

import sys
from time import perf_counter
import numpy as np

from radial.stream_sign_confidence import Policy, PRINT
from radial.glyph_sign import CATEGORIES

from research import fit_stream_sign_confidence as fit
from research.stream_open_sign_data import sha, write, read
from research.emit_stream_inline import cpu, receipt

SEAL = fit.ROOT / "freeze.json"
RESULT = fit.ROOT / "result.json"
LOG = fit.base.FILES / "confidence.npz"
SEED = 849711
N = 10000


def freeze(pin):
    assert __debug__ and not SEAL.exists() and not LOG.exists()
    t = perf_counter()
    job = cpu()
    assert sha(fit.TRAIN) == pin
    plan = read(fit.TRAIN)
    assert plan["inventory"] == fit.FIT and plan["models"] == fit.dependencies()
    _, x, rows = fit.variables("test")
    rules = plan["rules"]
    for key in ("small", "full"):
        pol = Policy(**rules[key]["policy"])
        rows[key + "_probs"], rows[key + "_utility"], rows[key] = pol.apply(x, rows["eligible"])
    cut = rules["scalar"]["selected"]["cutoff"]
    rows["scalar"] = rows["eligible"] & (rows["p"] >= cut) if cut is not None else np.zeros(len(x), bool)
    assert x.shape == (13701, 19)
    with LOG.open("xb") as f:
        np.savez(f, **rows)
    write(
        SEAL,
        dict(
            implementation=sha(__file__),
            fit=pin,
            source=fit.SEALED,
            ledger=sha(LOG),
            n=len(x),
            counts={k: int(rows[k].sum()) for k in rules},
            cpu=receipt(job, t),
        ),
    )
    print(sha(SEAL))


def raw(pin):
    assert sha(SEAL) == pin
    q = read(SEAL)
    assert (
        sha(fit.TRAIN) == q["fit"] and sha(LOG) == q["ledger"] and sha(__file__) == q["implementation"]
    )
    assert (
        sha(fit.old.LOG) == read(fit.old.SEAL)["ledger"]
        and sha(fit.old.SEAL) == q["source"] == fit.SEALED
    )
    return dict(np.load(LOG))


def paired(outcome, groups):
    n = np.bincount(groups)
    ana = outcome["full"]
    controls = {k: v for k, v in outcome.items() if k != "full"}
    counts = [np.bincount(groups, weights=ana.astype(int) - v) for v in controls.values()]
    diffs = np.column_stack(counts)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = []
    for i in range(0, N, 100):
        ix = rng.integers(len(n), size=(min(100, N - i), len(n)))
        draws.append(diffs[ix].sum(1) / n[ix].sum(1)[:, None])
    ci = np.quantile(np.vstack(draws), [0.025, 0.975], axis=0)
    return {
        k: dict(
            gained=int((ana & ~v).sum()),
            lost=int((~ana & v).sum()),
            delta=float(ana.mean() - v.mean()),
            interval=interval.tolist(),
        )
        for (k, v), interval in zip(controls.items(), ci.T, strict=True)
    }


def grade(pin):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and not RESULT.exists()
    rows = raw(pin)
    bank = fit.base.original("test")
    keys = fit.base.prior.query_labels("test", bank)
    assert np.array_equal(rows["slot"], np.load(fit.old.LOG)["slot"])
    earlier, strict = fit.old.controls(bank, keys)
    good = keys["label"] == rows["slot"]
    keep = {k: rows[k] for k in ("full", "small", "scalar")}
    keep["variant"] = np.load(fit.old.LOG)["keep"]
    keep["earlier"] = strict
    correct = {k: (earlier["earlier"] if k == "earlier" else good) for k in keep}
    groups = keys["identity"]
    assert len(groups) == 13701
    differences = paired({k: v & correct[k] for k, v in keep.items()}, groups)

    def detail(sub):
        return {
            k: fit.old.counts(correct[k][sub], v[sub], keys["missing"][sub]) for k, v in keep.items()
        }

    counts = rows["count"]
    periods = rows["kind"]
    all_rows = detail(np.ones(len(good), bool))
    v = all_rows["full"]
    checks = dict(
        accepted=v["correct"] >= 8582,
        precision=(v["precision"] or 0) >= 0.94,
        absent=v["false_unseen"] <= 6,
        earlier=differences["earlier"]["interval"][0] > 0,
    )
    record = dict(
        implementation=sha(__file__),
        seal=pin,
        prior=fit.PRIOR,
        characters=len(np.unique(groups)),
        all=all_rows,
        paired=differences,
        checks=checks,
        supports_extra=differences["small"]["interval"][0] > 0,
        sources={k: detail(keys["tag"] == k) for k in np.unique(keys["tag"]).tolist()},
        stage={k: detail(periods == i) for i, k in enumerate(CATEGORIES)},
        other=detail(periods >= PRINT),
        counts={
            str(lo) + "-" + str(hi - 1): detail((counts >= lo) & (counts < hi))
            for lo, hi in ((1, 5), (5, 20), (20, 100), (100, int(counts.max()) + 1))
        },
        cpu=receipt(cg, start),
    )
    write(RESULT, record)
    print(v, checks, sha(RESULT))


if __name__ == "__main__":
    {"freeze": freeze, "grade": grade}[sys.argv[1]](sys.argv[2])
