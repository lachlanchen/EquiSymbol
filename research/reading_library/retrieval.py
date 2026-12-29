"""Evaluate the complete rankings, conditioned on the fixed comparison volume."""

import sys
import numpy as np
from equisymbol.document_eye import index as ix
from . import study as b, seal


def draws(n):
    return np.random.Generator(np.random.PCG64(b.SEED)).integers(0, n, size=(10000, n))


def paired(x, y, idx):
    diff = np.asarray(x, float) - np.asarray(y, float)
    return dict(
        change=float(diff.mean()),
        limits=np.percentile(diff[idx].mean(1), [2.5, 97.5]).tolist(),
        gain=int((diff > 0).sum()),
        loss=int((diff < 0).sum()),
    )


def opened(pin):
    gate = b.read("seal", pin)
    old, eye, roster, units, scores = seal.original(gate["patch"])
    assert gate["roster"] == old["roster"] and gate["search"] == old["reader"]
    indices = seal.load_file(gate, seal.ORDER)
    assert set(indices) == set(scores) | {"exchanged"}
    for k, v in scores.items():
        assert np.array_equal(indices[k], np.argsort(-v, axis=1, kind="stable"))
    assert np.array_equal(indices["exchanged"], np.roll(indices["full"], -1, axis=0))
    return old, eye, roster, units, scores, indices


def summary(gold, ranks, scores):
    idx = draws(len(gold))
    results = {}
    values = {}
    for k, ordered in ranks.items():
        which = ordered == np.asarray(gold)[:, None]
        assert np.all(which.sum(1) == 1)
        pos = np.argmax(which, 1) + 1
        raw = scores[k] if k != "exchanged" else np.roll(scores["full"], -1, axis=0)
        ties = np.sum(raw == raw.max(1, keepdims=True), axis=1)
        values[k] = dict(top1=pos <= 1, top5=pos <= 5, top10=pos <= 10, rr=1 / pos)
        results[k] = {"top" + str(t): int((pos <= t).sum()) for t in (1, 5, 10)}
        results[k].update(
            rr=float((1 / pos).mean()),
            median=float(np.median(pos)),
            errors=int((pos > 1).sum()),
            ties=int((ties > 1).sum()),
            wrong_ties=int(((ties > 1) & (pos > 1)).sum()),
        )
    contrasts = {
        k: {m: paired(x, record[m], idx) for m, x in values["full"].items()}
        for k, record in values.items()
        if k != "full"
    }
    lower = {k: v["top1"]["limits"][0] for k, v in contrasts.items()}
    return dict(
        n=len(gold),
        totals=results,
        paired=contrasts,
        decision=dict(
            gain=all(lower[k] > 0 for k in ("unigram", "bigram", "patch", "exchanged")),
            order=lower["unordered"] > 0,
            uncertainty=lower["hard"] > 0,
        ),
    )


def main(pin):
    tick, bound = b.start(
        "retrieval", b.R / "retrieval.py", b.R / "seal.py", b.path("seal")
    )
    old, eye, roster, units, scores, indices = opened(pin)
    assert sorted(units[i]["page"] for i in range(b.N)) == list(range(b.N))
    assert set(ix.METHODS) | {"patch"} == set(scores)
    result = summary([r["page"] for r in units], indices, scores)
    print(result["totals"], flush=True)
    b.publish("retrieval", tick, bound, seal=pin, draws=10000, seed=b.SEED, **result)


if __name__ == "__main__":
    main(*sys.argv[1:])
