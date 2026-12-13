"""Freeze variant scores on all original optical vectors, then grade by family."""

from __future__ import annotations

import sys
from time import perf_counter
import numpy as np

from radial.stream_open_sign import decode, unit
from research import fit_stream_variants as fit
from research import grade_stream_open_sign as prior
from research.stream_open_sign_data import read, write, sha, LOCAL, TARGET
from research.stream_heritage import PUBLIC, roster
from research.emit_stream_inline import cpu, receipt

LOG = fit.FILES / "test.npz"
SEAL = fit.SOURCE / "freeze.json"
RESULT = fit.SOURCE / "result.json"
OLD = "c83e202e30e1fe735ffdc2d89293bfdbba67fda5c7b1e7de2b93fd43cc70d719"
EARLIER = "e991866f30ce417f66997f275c7fe9434f19e8ed1305ebe2da96756ba77999e7"
SEED = 849701
B = 10000


def freeze(pin):
    started = perf_counter()
    job = cpu()
    assert not LOG.exists() and not SEAL.exists()
    selected, rule = fit.restore(pin)
    fit.original("test")
    z, kind, history = prior.independent_scores("all", "test")
    tables = fit.inventories()
    table = tables[selected.mode]
    rankings = fit.rank_all(z, tables)
    values = fit.signals(table, selected, z, [rule.scale])
    p, ok = fit.decision(values, rule, table.n, history, kind)
    assert len(z) == 13701 and np.array_equal(values["slot"], rankings[fit.CANDIDATES.index(selected)])
    assert np.all((p >= 0) & (p <= 1))
    keep = ok & (p >= rule.threshold) if rule.threshold is not None else np.zeros(len(p), bool)
    np.savez(LOG, rank=rankings, kind=kind, p=p, eligible=ok, keep=keep, **values)
    write(
        SEAL,
        dict(
            fit=pin,
            implementation=sha(__file__),
            states=fit.STATES["test"],
            ledger=sha(LOG),
            n=len(z),
            retained=int(keep.sum()),
            ties=int((values["best"] == values["second"]).sum()),
            cost=receipt(job, started),
        ),
    )
    print(sha(SEAL), flush=True)


def controls(bank, keys):
    assert sha(prior.TEST) == OLD and sha(PUBLIC / "selective" / "result.json") == EARLIER
    a = read(PUBLIC / "selective" / "result.json")
    prev = PUBLIC / "selective" / "freeze.json"
    file = TARGET / "selective" / "outputs.npz"
    assert sha(prev) == a["freeze"] and sha(file) == read(prev)["ledger"]
    x = np.load(file)
    assert np.array_equal(x["source"], [r["sha"] for r in roster("test")])
    earlier = prior.earlier("test", keys)
    strict = x["direct"].astype(bool)
    assert (
        int(strict.sum()) == 9035
        and int((strict & earlier).sum()) == 8582
        and int((strict & keys["missing"]).sum()) == 6
    )
    record = LOCAL / "test-observations.npz"
    assert sha(record) == read(prior.TEST)["ledger"]
    logged = np.load(record)
    assert np.array_equal(earlier, logged["predecessor"])
    # Recreate the historical fixed-point reader, its uncompressed counterpart
    # and the discarded, unrestricted 13,331-way classifier.
    vector, kind, typical = prior.independent_scores("all", "test")
    centres = np.load(LOCAL / "all-dictionary.npz")
    slots = np.arange(len(bank["classes"]))
    fixed = prior.rank(vector, decode(centres["packedfull"]), slots)
    full = prior.rank(vector, centres["plainfull"], slots)
    assert np.array_equal(logged["full_packed"], fixed[0]) and np.array_equal(
        logged["full_plain"], full[0]
    )
    cutoff = read(prior.TEST)["all"]["retained"]["threshold"]
    selected = (kind < fit.PRINT) & (fixed[1] * typical >= cutoff)
    assert np.array_equal(selected, logged["full_retained"])
    values = np.load(LOCAL / "full-mapping.npy")
    order = prior.rank(vector, unit(np.load(LOCAL / "all.table.npy")), np.arange(len(values)))
    classifier = values[order[0]]
    assert np.array_equal(logged["full_temporary"], classifier)
    expected = np.array([r["label"] for r in roster("test")])
    historic = fixed[0][:, 0] == keys["label"]
    dense = full[0][:, 0] == keys["label"]
    proxy = classifier[:, 0] == expected
    assert [int(v.sum()) for v in (earlier, historic, dense, proxy)] == [10254, 9999, 10029, 10343]
    assert [int(v.sum()) for v in (selected, selected & historic, selected & keys["missing"])] == [
        8059,
        7643,
        53,
    ]
    return dict(earlier=earlier, packed=historic, plain=dense, unrestricted=proxy), strict


def paired(winner, others, group):
    _, ix = np.unique(group, return_inverse=True)
    freq = np.bincount(ix)
    change = winner[:, None].astype(np.int8) - np.stack(list(others.values()), axis=1).astype(np.int8)
    d = np.stack([np.bincount(ix, weights=v) for v in change.T], axis=1)
    rng = np.random.Generator(np.random.PCG64(SEED))
    # Each resampled character brings every one of its drawings.
    values = []
    for start in range(0, B, 128):
        pick = rng.integers(len(freq), size=(min(128, B - start), len(freq)))
        values.append(d[pick].sum(1) / freq[pick].sum(1)[:, None])
    bounds = np.quantile(np.vstack(values), [0.025, 0.975], axis=0)
    return {
        name: dict(
            prior=int(r.sum()),
            current=int(winner.sum()),
            gains=int((c > 0).sum()),
            losses=int((c < 0).sum()),
            delta=float(c.mean()),
            interval=ci.tolist(),
            n=len(c),
            labels=len(freq),
        )
        for (name, r), c, ci in zip(others.items(), change.T, bounds.T, strict=True)
    }


def counts(correct, keep, missing):
    known = ~missing
    n = int(keep.sum())
    accepted = int((correct & keep).sum())
    return dict(
        n=len(keep),
        forced=int(correct.sum()),
        accepted=n,
        correct=accepted,
        wrong=n - accepted,
        precision=accepted / n if n else None,
        coverage=float(keep.mean()),
        missing=int(missing.sum()),
        false_unseen=int((keep & missing).sum()),
        known_correct=int((known & correct).sum()),
    )


def summarize(scope, keys, current, keep, old, strict):
    local = {k: x[scope] for k, x in old.items()}
    local["accepted_correct"] = local["earlier"] & strict[scope]
    success = current[scope]
    accepted = keep[scope]
    missing = keys["missing"][scope]
    comparisons = paired(
        success, {k: x for k, x in local.items() if k != "accepted_correct"}, keys["identity"][scope]
    )
    comparisons.update(
        paired(
            success & accepted, dict(accepted_correct=local["accepted_correct"]), keys["identity"][scope]
        )
    )
    return dict(
        scores=counts(success, accepted, missing),
        previous=counts(local["earlier"], strict[scope], missing),
        paired=comparisons,
    )


def grade(pin):
    t = perf_counter()
    job = cpu()
    assert not RESULT.exists() and sha(SEAL) == pin
    record = read(SEAL)
    assert sha(LOG) == record["ledger"] and sha(__file__) == record["implementation"]
    candidate, _ = fit.restore(record["fit"])
    bank = fit.original("test")
    keys = prior.query_labels("test", bank)
    ref = keys["label"]
    old, strict = controls(bank, keys)
    results = np.load(LOG)
    keep = results["keep"]
    assert keep.sum() == record["retained"] and len(keep) == record["n"]
    correct = results["slot"] == ref
    assert np.array_equal(results["rank"][fit.CANDIDATES.index(candidate)], results["slot"])
    for name, c in (("single", 0), ("multiple", 5), ("classifier", 4)):
        old[name] = results["rank"][c] == ref
    allrows = np.ones(len(keep), bool)
    details = summarize(allrows, keys, correct, keep, old, strict)
    sources = {
        name: summarize(scope, keys, correct, keep, old, strict)
        for name, scope in prior.domains(keys, allrows).items()
    }
    m = details["scores"]
    checks = dict(
        overall=details["paired"]["earlier"]["interval"][0] > 0,
        accepted=m["correct"] >= 8582,
        precision=(m["precision"] or 0) >= 0.94,
        unsupported=m["false_unseen"] <= 6,
    )
    write(
        RESULT,
        dict(
            implementation=sha(__file__),
            freeze=pin,
            fit=record["fit"],
            prior=OLD,
            previous=EARLIER,
            all=details,
            by_source=sources,
            checks=checks,
            numerical_pass=all(checks.values()),
            beats_classifier=details["paired"]["classifier"]["interval"][0] > 0,
            cost=receipt(job, t),
        ),
    )
    print(m, checks, sha(RESULT), flush=True)


if __name__ == "__main__":
    {"freeze": freeze, "grade": grade}[sys.argv[1]](sys.argv[2])
