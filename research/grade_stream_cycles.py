"""Paired recount for short lexicons with arbitrary labels. Observe the full table first."""

from __future__ import annotations
import math
from time import perf_counter
import sys
import numpy as np
from research.score_stream_cycles import binding, check, location, SEAL
from research.stream_choice_cycles import ARMS, COUNTS, MINI, PUB, HOME, verify, views, ROSTER
from research.stream_choice_roster import confirm, bank, GOLD
from research.stream_exam_kit import read, sha, write, load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

RESULT = PUB / "result.json"
PRIVATE = HOME / "grades.jsonl.gz"
SEED = 523121


def close(pin):
    if not __debug__ or not pin or sha(SEAL) != pin:
        raise ValueError("missing cycle seal")
    state = read(SEAL)
    s = state["settings"]
    assert binding(s["preparation"]) == s
    setup = verify(s["preparation"])
    for arm in ARMS:
        assert state["arms"][arm]["system"]["label"] == arm
        for name in COUNTS:
            report = state["arms"][arm]["tasks"][name]
            rows = list(load_rows(location(arm, name), report["file"]))
            check(views(setup, arm, name), rows)
            assert len(rows) == report["views"]
            assert report["attempts"] == sum(len(q["scores"]) for q in rows)
            assert report["single_probes"] == 2 * len(rows[0]["scores"]) ** 2
    return state, setup


def one(cost, gold):
    # Column i always represents the option with original index i.
    size = len(cost)
    assert size >= 2 and all(len(a) == size for a in cost)
    rows = np.array(cost, dtype=np.float64)
    n = np.arange(size)
    original = (n[:, None] + n[None, :]) % size
    surface = rows.sum(2)
    mat = np.take_along_axis(surface, (n[None, :] - n[:, None]) % size, axis=1)
    local = np.take_along_axis(rows[:, :, 0], (n[None, :] - n[:, None]) % size, axis=1)
    groups = {}
    for label, m in (("joint", mat), ("spelling", local)):
        average = [math.fsum(v) / size for v in m.T]
        index = int(np.argmin(average))
        groups[label] = int(index in gold)
        groups[label + "_tie"] = int(average.count(min(average)) > 1)
        groups[label + "_first"] = int(index == 0)
        if label == "joint":
            groups["index"] = index
            groups["margin"] = sorted(average)[1] - min(average)
    picks = np.argmin(surface, axis=1)
    picked = original[n, picks]
    groups.update(
        original=int(picked[0] in gold),
        rotation=int(picked[1] in gold),
        original_first=int(picks[0] == 0),
        rotation_first=int(picks[1] == 0),
        original_word=int(mat[0].argmin()),
        rotated_word=int(picked[1]),
        both=int(picked[0] in gold and picked[1] in gold),
        stable=int(len(set(picked)) == 1),
        all=int(all(i in gold for i in picked)),
        order_ties=int(np.sum(np.sum(surface == surface.min(1, keepdims=True), axis=1) > 1)),
        mass=float(np.exp(-surface).sum(1).mean()),
    )
    return groups


def aggregate(rows):
    a = {k: np.array([r["values"][k]["joint"] for r in rows]) for k in ARMS}
    b = {k: np.array([r["values"][k]["original"] for r in rows]) for k in ARMS}
    delta = {k: a[k] - b[k] for k in ARMS}
    delta.update(model=a["ordinary"] - a[MINI], single=b["ordinary"] - b[MINI])
    unique, index = np.unique([r["group"] for r in rows], return_inverse=True)
    times = np.bincount(index)
    matrix = np.stack([np.bincount(index, weights=d) for d in delta.values()], axis=1)
    rng = np.random.Generator(np.random.PCG64(SEED))
    blocks = []
    n = len(unique)
    for i in range(100):
        idx = rng.integers(n, size=(100, n))
        blocks.append(matrix[idx].sum(1) / times[idx].sum(1)[:, None])
    intervals = np.quantile(np.concatenate(blocks), [0.025, 0.975], axis=0)
    result = {}
    for j, (k, d) in enumerate(delta.items()):
        result[k] = dict(
            delta=float(d.mean()),
            ci95=intervals[:, j].tolist(),
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
        )
    return result


def total(rows):
    out = {}
    for k in ARMS:
        records = [r["values"][k] for r in rows]
        info = {
            key: sum(r[key] for r in records)
            for key in records[0]
            if key not in ("mass", "index", "margin", "original_word", "rotated_word")
        }
        values = [r["mass"] for r in records]
        info.update(
            mass=math.fsum(values) / len(values),
            median_mass=float(np.median(values)),
            near=sum(r["margin"] < 0.001 for r in records),
        )
        out[k] = info
    return dict(
        n=len(rows),
        units=len({r["group"] for r in rows}),
        mean_chance=sum(r["chance"] for r in rows) / len(rows),
        counts=out,
        paired=aggregate(rows),
    )


def main(pin):
    t = perf_counter()
    root = cpu()
    assert not RESULT.exists() and not PRIVATE.exists()
    seal, head = close(pin)
    hdr = confirm(ROSTER)
    original = iter(load_rows(GOLD, hdr["truth"]))
    stats = {}
    details = []
    for test, n in COUNTS.items():
        requests = {arm: iter(views(head, arm, test)) for arm in ARMS}
        observations = {
            arm: iter(load_rows(location(arm, test), seal["arms"][arm]["tasks"][test]["file"]))
            for arm in ARMS
        }
        subset = []
        for i, example in enumerate(bank(test)):
            truth = next(original)
            assert truth == example.labels()
            record = dict(
                test=test,
                i=i,
                group=truth["group"],
                full=True,
                chance=len(truth["keys"]) / truth["n"],
                values={},
            )
            for arm in ARMS:
                costs = []
                for j in range(truth["n"]):
                    ask = next(requests[arm])
                    row = next(observations[arm])
                    assert row["order"] == j and row["i"] == i
                    if ask["lost"] > 0:
                        record["full"] = False
                    costs.append(row["scores"])
                record["values"][arm] = one(costs, truth["keys"])
            subset.append(record)
        assert len(subset) == n
        assert all(next(x, None) is None for x in observations.values())
        stats[test] = dict(all=total(subset), common=total([r for r in subset if r["full"]]))
        details += subset
        print(test, [stats[test]["all"]["counts"][k]["joint"] for k in ARMS])
    assert next(original, None) is None
    macro = {
        k: {
            f: float(np.mean([v["all"]["counts"][k][f] / v["all"]["n"] for v in stats.values()]))
            for f in ("original", "rotation", "both", "joint", "spelling", "all", "stable")
        }
        for k in ARMS
    }
    positive = {arm: all(v["all"]["paired"][arm]["ci95"][0] > 0 for v in stats.values()) for arm in ARMS}
    assert sha(SEAL) == pin
    write(
        RESULT,
        dict(
            freeze=pin,
            code=sha(__file__),
            sets=stats,
            positive=positive,
            consistent=all(positive.values()),
            macro=macro,
            private=save_rows(PRIVATE, details),
            seconds=seal["seconds"],
            cost=receipt(root, t),
        ),
    )
    print(sha(RESULT), positive, macro)


if __name__ == "__main__":
    main(sys.argv[1])
