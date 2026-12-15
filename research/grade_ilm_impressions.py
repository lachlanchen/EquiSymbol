"""Join the precommitted impression scores to isolated labels and estimate paired differences."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

from research.stream_legend import sha, read, write
from research import emit_ilm_impressions as blind
from research import prepare_ilm_impressions as data
from research import train_ilm_impressions as train
from radial.ilm import mark_learning as spec

OUT = data.PUB / "result.json"
PRIVATE = data.HOME / "ranks.npz"
EXAMPLES = data.HOME / "examples.json"
DRAW = 604226
REPETITIONS = 10000
COMPARE = (("predict", "detached"), ("predict", "moved"), ("moved", "detached"))


def enrollment(pin):
    # Authenticate all cases, models, scores and the source ledger before
    # looking at either the reference identities or the corresponding positions.
    f = blind.authenticate(pin)
    p = f["binding"]["preparation"]
    s = data.access(p, (*blind.NAMES, "addresses.json", "keys.json", "train_order.json"))
    assert s["source"] == data.binding()
    address = read(data.BANK / "addresses.json")
    ids = read(data.BANK / "keys.json")
    fitted = set(read(data.BANK / "train_order.json"))
    assert len(fitted) == s["training"]["positions"]
    assert not set(ids["transfer"]) & set(ids["calibration"])
    assert set(address) == set(data.PANELS)
    for style, row in address.items():
        canon = ids[blind.reference(style)]
        assert len(canon) == len(set(canon)) == s["panels"][style]["candidates"]
        assert not set(canon) & fitted
        assert len(row) == len(set(row)) == s["panels"][style]["kept"]
        assert min(row) >= 0 and max(row) < len(canon)
        assert sum(s["panels"][style]["excluded"].values()) + len(row) == len(canon)
    return f, s, ids, address


def rank(q, k, truth):
    target = np.asarray(truth, np.int32)
    if target.shape != (len(q),) or int(target.min()) < 0 or int(target.max()) >= len(k):
        raise ValueError("Bad reference positions")
    digest = sha256()
    columns = np.arange(len(k))[None, :]
    ranks = []
    for start, s in blind.blocks(q, k):
        digest.update(s.tobytes())
        cols = target[start : start + len(s), None]
        chosen = np.take_along_axis(s, cols, axis=1)
        earlier = (s > chosen) | ((s == chosen) & (columns < cols))
        ranks.append(earlier.sum(1) + 1)
    return np.concatenate(ranks).astype(np.int32), digest.hexdigest()


def join(f, method, style, truth):
    def load(kind):
        return np.load(blind.PATH / (method + "." + kind + ".npy"), allow_pickle=False)

    first = load(style + ".top")
    pos, checksum = rank(load(style), load(blind.reference(style)), truth)
    info = f["tables"][method]["panels"][style]
    assert checksum == info["scores"]
    assert len(pos) == info["n"]
    assert np.array_equal(first[:, 0] == truth, pos == 1)
    assert np.array_equal(first[:, 2] == truth, pos == 2)
    assert np.array_equal(first[:, 1] == first[:, 3], first[:, 4] > 1)
    return pos, first


def counts(pos):
    return dict(
        n=len(pos),
        top1=int((pos == 1).sum()),
        top5=int((pos <= 5).sum()),
        accuracy=float((pos == 1).mean()),
        reciprocal=float((1 / pos).mean()),
        median=float(np.median(pos)),
        worst=int(pos.max()),
    )


def contrasts(hit):
    # Rows are distinct characters. Reuse these draws across all contrasts
    # within a face without treating training replicates as new characters.
    keys = list(hit)
    n = len(hit[keys[0]])
    columns = []
    names = []
    results = {}

    def case(a, s):
        return hit[train.tag(a, s) if a != "raw" else "raw"].astype(np.int16)

    def add(name, arrays):
        names.append(name)
        columns.append(arrays.sum(0))
        results[name] = dict(
            seed_counts=arrays.sum(1).tolist(),
            seed_pp=(100 * arrays.mean(1)).tolist(),
            mean_pp=float(100 * arrays.mean()),
        )

    for a, b in COMPARE:
        add(a + "-" + b, np.stack([case(a, s) - case(b, s) for s in spec.SEEDS]))
    for a in spec.ARMS:
        add(a + "-raw", np.stack([case(a, s) - case("raw", s) for s in spec.SEEDS]))
        add(a + "-raw-first", (case(a, spec.SEEDS[0]) - case("raw", spec.SEEDS[0]))[None])
    d = np.column_stack(columns).astype(np.int8)
    per = np.asarray([len(results[j]["seed_counts"]) for j in names])
    assert np.abs(d).max() <= len(spec.SEEDS)
    g = np.random.Generator(np.random.PCG64(DRAW))
    out = []
    for begin in range(0, REPETITIONS, 100):
        idx = g.integers(n, size=(min(100, REPETITIONS - begin), n))
        out.append(d[idx].sum(axis=1, dtype=np.int32))
    boot = np.vstack(out).astype(np.float64) * 100 / (n * per)
    for j, name in enumerate(names):
        results[name]["paired95_pp"] = np.percentile(boot[:, j], [2.5, 97.5]).tolist()
    return results


def decision(report):
    auxiliary = {}
    for s in data.TEST:
        x = report[s]["contrasts"]
        auxiliary[s] = bool(
            min(x["predict-detached"]["seed_counts"]) > 0
            and x["predict-detached"]["paired95_pp"][0] > 0
            and x["predict-moved"]["paired95_pp"][0] > 0
        )
    passed = all(auxiliary.values())
    a = "predict" if passed else "detached"
    key = train.tag(a, spec.SEEDS[0])
    ok = {}
    for s in data.TEST:
        x = report[s]
        ok[s] = (
            x["n"] >= 1024
            and x["methods"][key]["accuracy"] > 0.5
            and x["contrasts"][a + "-raw-first"]["paired95_pp"][0] > 0
        )
    return dict(
        auxiliary_faces=auxiliary,
        auxiliary=passed,
        candidate=key,
        practical_faces=ok,
        opt_in=all(ok.values()),
        default_changed=False,
    )


def example(keys, truth, rankings, tops, method):
    seed = spec.SEEDS[0]
    p = train.tag("predict", seed)
    d = train.tag("detached", seed)
    good = {k: v == 1 for k, v in rankings.items()}
    choices = {}
    for category, mask in (
        ("first_hit", good[method]),
        ("first_error", ~good[method]),
        ("prediction_gain", good[p] & ~good[d]),
        ("prediction_loss", good[d] & ~good[p]),
        ("raw_gain", good[method] & ~good["raw"]),
        ("raw_loss", good["raw"] & ~good[method]),
    ):
        selected = np.flatnonzero(mask)
        choices[category] = None
        if len(selected):
            i = int(selected[0])
            choices[category] = dict(
                query=i,
                correct=int(truth[i]),
                identity=keys[truth[i]],
                results={
                    route: dict(
                        first=int(top[i, 0]),
                        rank=int(rankings[route][i]),
                        first_identity=keys[int(top[i, 0])],
                        runner_up=int(top[i, 2]),
                        best=float(top[i, 1]),
                        next=float(top[i, 3]),
                    )
                    for route, top in tops.items()
                },
            )
    return choices


def main(pin):
    tick = perf_counter()
    root = data.cpu()
    if any(x.exists() for x in (OUT, PRIVATE, EXAMPLES)):
        raise FileExistsError(OUT)
    f, s, ids, addresses = enrollment(pin)
    reported = {}
    details = {}
    ranks = {}
    for face in data.PANELS:
        truth = addresses[face]
        panel = s["panels"][face]
        methods = {}
        top = {}
        for k in blind.METHODS:
            pos, top[k] = join(f, k, face, truth)
            methods[k] = pos
            ranks[face + "_" + k] = pos
        details[face] = (methods, top)
        d = contrasts({k: r == 1 for k, r in methods.items()})
        reported[face] = dict(
            n=len(truth),
            candidates=panel["candidates"],
            excluded=panel["excluded"],
            unavailable=1 - len(truth) / panel["candidates"],
            methods={k: counts(v) for k, v in methods.items()},
            contrasts=d,
        )
        print(face, [int((x == 1).sum()) for x in methods.values()], flush=True)
    rule = decision(reported)
    specimens = {
        g: example(ids[blind.reference(g)], addresses[g], *details[g], rule["candidate"])
        for g in data.PANELS
    }
    assert all(specimens[g]["first_hit"] is not None for g in data.TEST) or not rule["opt_in"]
    assert f == blind.authenticate(pin)
    write(EXAMPLES, specimens)
    np.savez_compressed(PRIVATE, **ranks)
    cost = data.receipt(root, tick)
    assert not cost["swap_bytes"] and cost["seconds"] < 2700
    write(
        OUT,
        dict(
            freeze=pin,
            program=sha(Path(__file__)),
            ranks=sha(PRIVATE),
            examples=sha(EXAMPLES),
            parameters=f["binding"]["parameters"],
            panels=reported,
            decision=rule,
            draws=REPETITIONS,
            seed=DRAW,
            cost=cost,
        ),
    )
    print(sha(OUT), rule, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
