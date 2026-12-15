"""Evaluate all frozen addresses against their physical bank positions."""

from __future__ import annotations
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from research import emit_ilm_relations as emit
from research.stream_legend import read, write, sha

data = emit.data
RESULT = data.PUBLIC / "result.json"
CONTRASTS = (
    ("native", "pairs"),
    ("native", "moved"),
    ("qwen", "pairs"),
    ("qwen", "native"),
    *((a, "detached") for a in emit.ARMS),
)
B = 10000
SEED = 604229


def paired(hit):
    # Same resampling for all comparisons. Entries count successes over three seeds.
    rng = np.random.Generator(np.random.PCG64(SEED))
    diff = np.array([hit[a] - hit[b] for a, b in CONTRASTS], dtype=np.int8)
    d, n = diff.shape
    boot = np.zeros((d, B), np.int32)
    for i in range(0, B, 100):
        selected = rng.integers(0, n, size=(100, n), dtype=np.int32)
        for j, row in enumerate(diff):
            boot[j, i : i + 100] = row[selected].sum(1, dtype=np.int32)
    return {
        f"{a}-{b}": dict(
            delta=float(diff[j].sum() / (3 * n)),
            ci=(np.quantile(boot[j], [0.025, 0.975]) / (3 * n)).tolist(),
            identity_won=int((diff[j] > 0).sum()),
            identity_lost=int((diff[j] < 0).sum()),
            identity_tied=int((diff[j] == 0).sum()),
        )
        for j, (a, b) in enumerate(CONTRASTS)
    }


def decision(panels, smaller):
    primary = list(data.FACES)
    valid = all(panels[p]["n"] >= 512 for p in primary)

    def best(a, b):
        return valid and all(panels[p]["contrasts"][f"{a}-{b}"]["ci"][0] > 0 for p in primary)

    def close(a):
        k = f"{a}-detached"
        return (
            valid
            and smaller
            and all(panels[p]["contrasts"][k]["ci"][0] > -0.01 for p in primary)
            and all(panels[p]["contrasts"][k]["delta"] >= -0.01 for p in data.data.TEST)
        )

    relation = dict(
        native=best("native", "pairs") and best("native", "moved"),
        qwen=best("qwen", "pairs") and best("qwen", "native"),
    )
    parity = {arm: close(arm) for arm in emit.ARMS}
    candidates = ["pairs"] + [a for a in ("native", "qwen") if relation[a]]
    return dict(
        qualified=valid,
        capacity=smaller,
        relations=relation,
        close=parity,
        optical=next((a for a in reversed(candidates) if parity[a]), None),
    )


def check_capacity(f):
    for s in emit.SEEDS:
        prev = f[f"{s}-detached"]
        for a in emit.ARMS:
            new = f[f"{s}-{a}"]
            if new["model"]["parameters"] * 2 >= prev["model"]["parameters"] or any(
                new["index"][k] * 2 > prev["index"][k] for k in data.KEYS
            ):
                return False
    return True


def main(pin):
    start = perf_counter()
    root = data.data.cpu()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    joint = emit.validate(pin)
    info = data.validate(joint["bindings"]["preparation"], labels=True)
    truth = read(data.BANK / data.LABEL)
    old = read(data.alphabet.RESULT)
    assert old["private"] == sha(data.alphabet.ROWS)
    archive = read(data.alphabet.ROWS)
    panels = {}
    for p in data.PANELS:
        gold = np.array(truth[p])
        limit = info[data.gallery(p)]
        n = len(gold)
        assert (
            n == info["faces"][p]["kept"]
            and len(set(gold)) == n
            and np.all((gold >= 0) & (gold < limit))
        )
        scores = {}
        hits = {}
        for key in emit.ORDER:
            with np.load(emit.ROOT / (key + ".npz"), allow_pickle=False) as f:
                ix = f["rank_" + p]
                val = f["score_" + p]
            assert ix.shape == val.shape == (n, 5) and np.all((ix >= 0) & (ix < limit))
            assert np.isfinite(val).all() and (np.diff(val, axis=1) <= 0).all()
            assert (np.diff(np.sort(ix, axis=1), axis=1) > 0).all()
            if p in data.data.TEST and key == "604223-detached":
                assert [int(r["full"]["position"]) for r in archive[p]] == ix[:, 0].tolist()
                assert [int(r["gold"]) for r in archive[p]] == gold.tolist()
            a = key.split("-", 1)[1]
            good = ix == gold[:, None]
            scores[key] = dict(
                top1=int(good[:, 0].sum()),
                top5=int(good.any(axis=1).sum()),
                ties=int((val[:, 0] == val[:, 1]).sum()),
            )
            hits.setdefault(a, np.zeros(n, np.int8))
            hits[a] += good[:, 0]
        panels[p] = dict(
            n=n,
            width=limit,
            models=scores,
            mean={a: float(v.mean() / 3) for a, v in hits.items()},
            contrasts=paired(hits),
        )
        print(p, panels[p]["mean"], flush=True)
    assert emit.validate(pin) == joint
    cost = data.data.receipt(root, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    action = decision(panels, check_capacity(joint["models"]))
    write(
        RESULT,
        dict(
            freeze=pin,
            code=sha(Path(__file__)),
            labels=info["files"][data.LABEL],
            prior=data.PAST,
            draws=B,
            seed=SEED,
            panels=panels,
            decision=action,
            cost=cost,
        ),
    )
    print(sha(RESULT), action)


if __name__ == "__main__":
    main(*sys.argv[1:])
