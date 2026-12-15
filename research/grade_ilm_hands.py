"""A guarded post-freeze join for contact with real handwriting."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

from research import compare_ilm_hands as compare, prepare_ilm_hands as data
from research import emit_ilm_hands as run
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows

RESULT = data.PUB / "result.json"
LEDGER = data.HOME / "outcomes.npz"
SEED = 604227
NBOOT = 10000
ARMS = tuple(a + "_" + v for a in run.ARMS for v in compare.banks(a))
PAIRS = (
    ("detached_one", "qwen_one"),
    ("detached_one", "raw_one"),
    ("predict_one", "detached_one"),
    ("predict_one", "moved_one"),
    *((a + "_many", a + "_one") for a in run.ARMS),
)


def classes(tags):
    groups, which, ns = np.unique(tags, return_inverse=True, return_counts=True)
    assert len(groups) == len(ns) and ns.sum() == len(tags)
    return groups, which, ns


def bootstrap(counts, sums):
    """Each sampled cluster contributes all its observations to both arms."""
    if not len(counts) or sums.shape[0] != len(counts) or min(counts) < 1:
        raise ValueError("Supply the counts of the eligible clusters")
    rng = np.random.Generator(np.random.PCG64(SEED))
    boot = []
    for start in range(0, NBOOT, 64):
        draws = rng.integers(len(counts), size=(min(NBOOT - start, 64), len(counts)))
        multiplicity = np.stack([np.bincount(row, minlength=len(counts)) for row in draws])
        boot.append((multiplicity @ sums) / (multiplicity @ counts)[:, None])
    return np.percentile(np.concatenate(boot) * 100, [2.5, 97.5], axis=0)


def paired(hits, mask, characters, writers):
    matrix = np.column_stack([hits[a][mask].astype(np.int64) - hits[b][mask] for a, b in PAIRS])
    metrics = {
        a + "-vs-" + b: dict(
            n=len(d), gain=int((d == 1).sum()), loss=int((d == -1).sum()), delta_pp=float(100 * d.mean())
        )
        for (a, b), d in zip(PAIRS, matrix.T, strict=True)
    }
    for typ, labels in (("character", characters), ("writer", writers)):
        ids, which, counts = classes(labels[mask])
        totals = np.zeros((len(ids), matrix.shape[1]), np.int64)
        np.add.at(totals, which, matrix)
        ci = bootstrap(counts, totals)
        for record, sums, limits in zip(metrics.values(), totals.T, ci.T, strict=True):
            record[typ] = dict(
                groups=len(ids),
                cluster_mean_pp=float(100 * np.mean(sums / counts)),
                interval_pp=limits.tolist(),
            )
    for record in metrics.values():
        record["gain_supported"] = all(record[k]["interval_pp"][0] > 0 for k in ("character", "writer"))
    return metrics


def lookup(truth, positions, full):
    if len(full) != len(positions) or full.ndim != 2 or full.shape[1] != 5:
        raise ValueError("One top-five table per nonblank observation")
    row = np.zeros((len(truth), 2), np.bool_)
    row[positions, 0] = truth[positions] == full[:, 0]
    row[positions, 1] = (truth[positions, None] == full).any(1)
    return row


def report(mask, labels, arms):
    n = int(mask.sum())
    table = {}
    groups, which, counts = classes(labels[mask])
    for key, z in arms.items():
        a, b = z[mask].sum(axis=0)
        mean = None
        if n:
            per = np.bincount(which, weights=z[mask, 0], minlength=len(groups))
            mean = float(np.mean(per / counts))
        table[key] = dict(top1=int(a), top5=int(b), equal_character=mean)
    return dict(n=n, labels=len(groups), arms=table)


def names(pin):
    # Lookup table and STUST answer columns are both inaccessible to inference.
    joint = compare.authenticate(pin)
    metadata = data.authenticate(joint["source"], (data.NAMED,))
    p = metadata["bindings"]["print_source"]
    prev = data.printset
    prev.access(p, ("keys.json", "train_order.json", "fit.u8"))
    original = read(data.BANK / data.NAMED)
    sets = read(prev.BANK / "keys.json")
    sets["training"] = read(prev.BANK / "train_order.json")
    assert len(original) == data.N and sorted(set(original), key=data.position) == original
    assert {k for group in sets.values() for k in group} == set(original)
    assert sum(len(k) for k in sets.values()) == len(original)
    slot = {c: i for i, c in enumerate(original)}
    status = {c: s for s, group in sets.items() for c in group}
    old = data.handwriting
    members = load_rows(old.TRUTH, read(old.STORE)["key"])
    records = list(zip(members, old.identity(old.source()), strict=True))
    assert len(records) == data.TOTAL
    counts = Counter()
    ordinals = []
    writers = []
    origin = []
    truth = []
    selected = []
    for i, (row, (c, w)) in enumerate(records):
        assert i == row["i"] and c == row["label"] and w == row["writer"]
        keep = row["reason"] == "retain"
        code = ord(c) if c and len(c) == 1 and not c.isspace() else -1
        if keep:
            assert code != -1
        counts[row["reason"]] += 1
        selected.append(keep)
        ordinals.append(code)
        writers.append(w)
        origin.append(status.get(code, "outside"))
        truth.append(slot.get(code, -1))
    assert counts == read(old.STORE)["all"]["reason"] and sum(selected) == data.SIZE
    return joint, counts, tuple(np.array(x) for x in (selected, ordinals, writers, origin, truth))


def exposure():
    images = (data.BANK / data.QUERY).read_bytes()
    nonempty = np.zeros(data.TOTAL, dtype=bool)
    where = {}
    for j in range(data.TOTAL):
        im = images[data.AREA * j : data.AREA * (j + 1)]
        if im != data.BLANK:
            assert im not in where
            where[im] = j
            nonempty[j] = True

    # Keep indices in file coordinates, including empty rows.
    def present(file):
        marks = np.zeros(data.TOTAL, dtype=bool)
        with file.open("rb") as f:
            for tile in iter(lambda: f.read(data.AREA), b""):
                if tile in where:
                    marks[where[tile]] = True
        return marks

    return nonempty, present(data.printset.BANK / "fit.u8"), present(data.BANK / data.BOOK)


def decision(costs, deltas):
    by_accuracy = deltas["detached_one-vs-qwen_one"]["gain_supported"]
    checks = dict(
        fewer_weights=costs["weights"] >= 100,
        higher_throughput=costs["batch"]["factor"] >= 100,
        accuracy=by_accuracy,
        speed_claim=by_accuracy and costs["weights"] >= 100 and costs["batch"]["factor"] >= 100,
    )
    return checks


def main(pin):
    start = perf_counter()
    root = data.cpu()
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError(RESULT)
    joint, counts, (primary, code, writer, origin, truth) = names(pin)
    active, trained, reference = exposure()
    ids = np.flatnonzero(active)
    old = data.handwriting
    assert len(ids) == joint["active"] and np.array_equal(ids, compare.arrays("raw", "active"))
    assert len(set(writer[primary])) == 6 and len(set(code[primary])) == 13063
    cases = {}
    for arm in run.ARMS:
        for v in compare.banks(arm):
            cases[arm + "_" + v] = lookup(truth, ids, compare.arrays(arm, v + "_positions"))
    assert tuple(cases) == ARMS
    writer_groups = {
        f"writer_{j+1}": primary & (writer == v) for j, v in enumerate(sorted(set(writer[primary])))
    }
    cohorts = dict(
        primary=primary,
        all=np.ones_like(primary),
        excluded=~primary,
        clean=primary & ~trained & ~reference,
        **{s: primary & (origin == s) for s in ("training", "calibration", "transfer", "outside")},
        **writer_groups,
    )
    reports = {k: report(mask, code, cases) for k, mask in cohorts.items()}
    comparisons = {}
    for split in ("primary", "transfer"):
        if reports[split]["n"]:
            comparisons[split] = paired(
                {k: v[:, 0] for k, v in cases.items()}, cohorts[split], code, writer
            )
    policy = decision(joint["compared"], comparisons["primary"])
    np.savez_compressed(LEDGER, **cases, **{"retain_" + k: m for k, m in cohorts.items()})
    assert pin == sha(run.FROZEN) and data.INVENTORY == sha(old.STORE)
    cost = data.receipt(root, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        RESULT,
        dict(
            freeze=pin,
            program=sha(Path(__file__)),
            labels=read(old.STORE)["key"],
            ledger=sha(LEDGER),
            split=counts,
            panels=reports,
            paired=comparisons,
            emitted=int(active.sum()),
            exposure=dict(
                training=int((primary & trained).sum()),
                reference=int((primary & reference).sum()),
                both=int((primary & reference & trained).sum()),
            ),
            evaluated_banks=list(ARMS),
            seed=SEED,
            draws=NBOOT,
            decision=policy,
            cost=cost,
        ),
    )
    print(sha(RESULT), policy, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
