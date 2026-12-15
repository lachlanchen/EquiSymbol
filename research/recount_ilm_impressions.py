"""Independent count of all ranks, competition ties and paired character intervals."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from research import prepare_ilm_impressions as data, grade_ilm_impressions as score
from research.stream_legend import write, read, sha


OUT = data.PUB / "recount.json"
SEEDS = (604223, 604224, 604225)
METHODS = ("raw", *[f"{seed}-{name}" for seed in SEEDS for name in ("detached", "predict", "moved")])


def measurements(file, query, keys, gold, expected):
    x = query.astype("d")
    y = keys.astype("d")
    z = gold.astype(np.int32)
    bound = 0.0
    sums = 0
    ties = 0
    for i in range(0, len(x), 64):
        # A separate multiplication routine and a stable sort, with the
        # column position as the second key. The exact ranks are 1-based.
        cos = x[i : i + 64] @ y.T
        rows = np.arange(len(cos))
        order = np.argsort(-cos, axis=1, kind="stable")
        truth = z[i : i + len(rows)]
        col = (order == truth[:, None]).argmax(1) + 1
        record = file[i : i + len(rows)]
        if not (
            np.array_equal(order[:, :2], record[:, [0, 2]])
            and np.array_equal(col, expected[i : i + len(rows)])
        ):
            raise ArithmeticError("Position changed with independent sort")
        held = cos[rows[:, None], order[:, :2]]
        peak = (cos == held[:, 0, None]).sum(1)
        assert np.array_equal(peak, record[:, 4])
        ties += int((peak > 1).sum())
        bound = max(bound, float(np.abs(held - record[:, [1, 3]]).max()))
        sums += cos.size
    assert bound < 1e-11
    return sums, bound, ties


def intervals(n, differences):
    rng = np.random.Generator(np.random.PCG64(604226))
    # Recount multinomially via integer multiplicities. Preserve each whole
    # column of the paired seed difference, including common character errors.
    pieces = []
    for _ in range(100):
        draw = rng.integers(0, n, (100, n))
        weights = np.stack([np.bincount(row, minlength=n) for row in draw])
        pieces.append(weights.astype(np.float64) @ differences)
    return np.quantile(np.concatenate(pieces), [0.025, 0.975], axis=0) * 100 / n


def check_intervals(hits, ref):
    def obs(method, seed):
        return hits[method if method == "raw" else str(seed) + "-" + method].astype(int)

    parts = []
    checks = []
    for name, item in ref.items():
        a, b, *special = name.split("-")
        sel = SEEDS[:1] if special else SEEDS
        delta = np.stack([obs(a, key) - obs(b, key) for key in sel])
        parts.append(delta.mean(0))
        assert item["seed_counts"] == [int(x.sum()) for x in delta]
        assert np.allclose(item["seed_pp"], delta.mean(1) * 100, rtol=0, atol=1e-12)
        assert abs(item["mean_pp"] - delta.mean() * 100) < 1e-12
        checks.append(item["paired95_pp"])
    estimated = intervals(len(parts[0]), np.stack(parts).T)
    gap = np.max(np.abs(estimated.T - np.array(checks)))
    assert gap < 1e-10
    return float(gap)


def choices(panels):
    eligible = True
    for label in ("kai", "jason"):
        x = panels[label]["contrasts"]
        for other in ("detached", "moved"):
            eligible &= x["predict-" + other]["paired95_pp"][0] > 0
        eligible &= all(v > 0 for v in x["predict-detached"]["seed_pp"])
    name = "predict" if eligible else "detached"
    key = "604223-" + name
    use = all(
        panels[s]["n"] >= 1024
        and 2 * panels[s]["methods"][key]["top1"] > panels[s]["n"]
        and panels[s]["contrasts"][name + "-raw-first"]["paired95_pp"][0] > 0
        for s in ("kai", "jason")
    )
    return dict(auxiliary=eligible, candidate=key, opt_in=use)


def review(pin):
    if not __debug__ or sha(score.OUT) != pin:
        raise ValueError("Require published grade checksum")
    g = read(score.OUT)
    if (
        g["program"] != sha(Path(score.__file__))
        or g["examples"] != sha(score.EXAMPLES)
        or g["ranks"] != sha(score.PRIVATE)
    ):
        raise ValueError("Material altered after grade")
    f, s, ids, truth = score.enrollment(g["freeze"])
    return g, f, s, ids, truth


def main(pin):
    start = perf_counter()
    root = data.cpu()
    if OUT.exists():
        raise FileExistsError(OUT)
    g, f, s, _, truth = review(pin)
    details = {}
    with np.load(score.PRIVATE, allow_pickle=False) as store:
        assert len(store.files) == len(METHODS) * 3
        for style in ("long", "kai", "jason"):
            ref = g["panels"][style]
            candidates = "calibration" if style == "long" else "transfer"
            assert len(truth[style]) == ref["n"] == s["panels"][style]["kept"]
            assert abs(ref["unavailable"] - sum(ref["excluded"].values()) / ref["candidates"]) < 1e-14
            records = {}
            hits = {}
            for name in METHODS:

                def table(label):
                    return np.load(
                        data.HOME / "blind" / (name + "." + label + ".npy"), allow_pickle=False
                    )

                ranks = store[style + "_" + name]
                top = table(style + ".top")
                n, delta, ties = measurements(
                    top, table(style), table(candidates), np.array(truth[style]), ranks
                )
                sealed = f["tables"][name]["panels"][style]
                assert (n, ties) == (sealed["pairs"], sealed["top_ties"])
                actual = ref["methods"][name]
                hits[name] = top[:, 0] == truth[style]
                assert int(hits[name].sum()) == actual["top1"]
                assert int(np.count_nonzero(ranks < 6)) == actual["top5"]
                assert abs(sum(1 / int(k) for k in ranks) / len(ranks) - actual["reciprocal"]) < 1e-12
                assert float(np.median(ranks)) == actual["median"] and int(max(ranks)) == actual["worst"]
                records[name] = dict(dot_products=n, max_top_two_error=delta, top_ties=ties)
            ci = check_intervals(hits, ref["contrasts"])
            details[style] = dict(
                ranks=len(hits) * len(truth[style]),
                methods=records,
                intervals=len(ref["contrasts"]),
                max_ci_error_pp=ci,
            )
            print(style, ci, flush=True)
    conclusion = choices(g["panels"])
    assert (
        all(g["decision"][k] == v for k, v in conclusion.items())
        and not g["decision"]["default_changed"]
    )
    cost = data.receipt(root, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        OUT, dict(grade=pin, source=sha(Path(__file__)), panels=details, decision=conclusion, cost=cost)
    )
    print(sha(OUT), conclusion, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
