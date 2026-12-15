"""Post-freeze integrity, decision and paired uncertainty for fixed-buffer serving."""

from __future__ import annotations

from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import numpy as np
from research import grade_ilm_hands as grade, graph_ilm_hands as release, recount_ilm_hands as verify
from research.stream_legend import sha, read, write

data = release.data
RESULT = release.PUB / "result.json"


def open_outputs(pin):
    if not __debug__ or sha(release.FREEZE) != pin:
        raise ValueError("external output digest needed")
    f = read(release.FREEZE)
    source = f["bindings"]["archive"]
    assert f["bindings"] == release.binding(source) and f["n"] == 55525 and f["keys"] == data.N
    assert f["files"] == {p.name: sha(p) for p in release.HOME.iterdir()} and len(f["files"]) == 18

    def load(name, receipt, n):
        file = name + ".npy"
        assert f["files"][file] == receipt["digest"]
        a = np.load(release.HOME / file, allow_pickle=False)
        assert a.shape == (n,) and a.dtype == np.dtype("<i4") and a.min() >= 0 and a.max() < data.N
        return a

    full = {a + "_" + m: load(a + "_" + m, f["full"][a + "_" + m], f["n"]) for a, m in release.combos()}
    samples = {}
    for tag, (n, width) in release.PANELS.items():
        p = f["timings"][tag]
        assert p["panel"] == n and p["width"] == width
        assert len(p["schedule"]) == release.REPS and all(
            sorted(q) == sorted(full) for q in p["schedule"]
        )
        for name, z in p["runs"].items():
            assert (
                len(z["times"]) == release.REPS
                and min(z["times"]) > 0
                and median(z["times"]) == z["median"]
            )
        samples[tag] = {k: load(tag + "_" + k, p["runs"][k], n) for k in full}
        assert all(np.array_equal(full[k][:n], samples[tag][k]) for k in full) if width > 1 else True
    pairs = {}
    for arm in release.TRIALS:
        for tag, d in {"entire": full, **samples}.items():
            a = d[arm + "_eager"]
            b = d[arm + "_graph"]
            key = "detached" if arm == "half" else arm
            prev = (
                release.compare.arrays(key, "one_positions")[:, 0]
                if tag == "entire"
                else release.compare.arrays(key, "warm_" + tag)
            )
            assert prev.shape == b.shape
            pairs[arm + "_" + tag] = dict(
                n=len(b),
                graph_changes=int((a != b).sum()),
                eager_vs_previous=int((a != prev).sum()),
                graph_vs_previous=int((b != prev).sum()),
            )
    return f, full, pairs


def timing(f):
    times = {}
    for tag, panel in f["timings"].items():
        t = panel["runs"]
        best = {a: min(t[a + "_" + m]["median"] for m in release.PASSES) for a in release.TRIALS}
        groups = {}
        for method in release.TRIALS:
            a = t[method + "_eager"]
            b = t[method + "_graph"]
            groups[method] = dict(
                eager_over_graph=a["median"] / b["median"],
                fastest_ms=best[method] * 1000,
                fastest_qwen_ratio=best["qwen"] / best[method],
                separation=min(min(t["qwen_" + m]["times"]) for m in release.PASSES) / max(b["times"]),
                minimum_seconds=min(b["times"]),
                maximum_seconds=max(b["times"]),
            )
        times[tag] = dict(
            arms=groups,
            half_advantage=best["detached"] / best["half"],
            half_separated=min(min(t["detached_" + m]["times"]) for m in release.PASSES)
            > max(t["half_graph"]["times"]),
        )
    return times


def delta(a, b, labels):
    # chance of landing on the right key under each encoding and its paired change
    correct = (labels >= 0) & (labels == a)
    control = (labels >= 0) & (labels == b)
    n = len(a)
    return dict(
        n=n,
        correct=int(correct.sum()),
        comparator=int(control.sum()),
        changed=int((a != b).sum()),
        agreement=float((a == b).mean()),
        gains=int((correct & ~control).sum()),
        losses=int((control & ~correct).sum()),
        change_pp=float(100 * (int(correct.sum()) - int(control.sum())) / n),
    )


def interval(correct, ref, which):
    _, idx, count = grade.classes(which)
    s = np.bincount(idx, weights=correct.astype(np.int64) - ref.astype(np.int64)).astype(np.int64)[
        :, None
    ]
    return grade.bootstrap(count, s)[:, 0].tolist()


def main(pin, old_pin, review_pin):
    start = perf_counter()
    root = data.cpu()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    f, full, pairs = open_outputs(pin)
    assert sha(grade.RESULT) == old_pin and sha(verify.OUT) == review_pin
    prior = read(grade.RESULT)
    assert prior["freeze"] == f["bindings"]["archive"] and read(verify.OUT)["grade"] == old_pin
    joint, _, (primary, character, writer, origin, truth) = grade.names(prior["freeze"])
    assert joint["active"] == f["n"] and joint["board_common"]
    active = release.compare.arrays("detached", "active")
    assert len(active) == f["n"] and np.all(np.diff(active) > 0)
    # -2 is an abstention. -1 is a target outside the available keys.
    outcomes = {}
    for name, p in full.items():
        v = np.full_like(truth, -2)
        v[active] = p
        outcomes[name] = v
    samples = {}
    masks = dict(primary=primary, transfer=primary & (origin == "transfer"), all=np.ones_like(primary))
    for cohort, mask in masks.items():
        rows = {k: v[mask] for k, v in outcomes.items()}
        scores = {}
        for arm in release.TRIALS:
            for mode in release.PASSES:
                name = arm + "_" + mode
                scores[name] = delta(rows[name], rows["qwen_" + mode], truth[mask])
            scores[arm + "_vs_detached"] = delta(
                rows[arm + "_graph"], rows["detached_graph"], truth[mask]
            )
        samples[cohort] = scores
    by = samples["primary"]
    intervals = {}
    answers = {k: (v == truth) & (truth >= 0) for k, v in outcomes.items()}
    for arm in ("detached", "half"):
        intervals[arm] = {
            name: interval(
                answers[arm + "_graph"][primary], answers["qwen_graph"][primary], labels[primary]
            )
            for name, labels in (("character", character), ("writer", writer))
        }
    t = timing(f)
    matches = all(v["graph_changes"] == 0 for v in pairs.values())
    exact = all(v["graph_vs_previous"] == 0 for k, v in pairs.items() if not k.startswith("half_"))
    if exact:
        assert all(
            by[a + "_graph"]["correct"] == prior["panels"]["primary"]["arms"][a + "_one"]["top1"]
            for a in ("detached", "qwen")
        )
        assert all(
            np.allclose(
                x,
                prior["paired"]["primary"]["detached_one-vs-qwen_one"][k]["interval_pp"],
                rtol=0,
                atol=1e-10,
            )
            for k, x in intervals["detached"].items()
        )
    changes = by["half_vs_detached"]
    ok = matches and exact
    criteria = dict(
        preserved=ok,
        agreement=changes["agreement"] >= 0.999,
        accuracy=changes["change_pp"] >= -0.10,
        faster=all(r["half_advantage"] > 1 for r in t.values()),
        all_rounds_faster=all(r["half_separated"] for r in t.values()),
    )
    permit = all(criteria.values())
    claims = {}
    for arm in ("detached", "half"):
        conditions = dict(
            quality=all(v[0] > 0 for v in intervals[arm].values()),
            weights=joint["compared"]["weights"] >= 100,
            batch=t["batch"]["arms"][arm]["fastest_qwen_ratio"] >= 100,
            precision=ok and (arm == "detached" or permit),
        )
        claims[arm] = dict(criteria=conditions, eligible=all(conditions.values()))
    cost = data.receipt(root, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        RESULT,
        dict(
            program=sha(Path(__file__)),
            freeze=pin,
            prior=old_pin,
            prior_recount=review_pin,
            pairs=pairs,
            answers=samples,
            intervals=intervals,
            timing=t,
            half=criteria,
            allow_half=permit,
            claims=claims,
            cost=cost,
        ),
    )
    print(sha(RESULT), criteria, claims, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
