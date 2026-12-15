"""Reconstruct hand-to-print outcomes from original STUST labels and two retrieval implementations."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import pyarrow.parquet as pq

from research import prepare_ilm_hands as data, compare_ilm_hands as release
from research import grade_ilm_hands as grade, replay_ilm_hands as replay
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha

OUT = data.PUB / "recount.json"
NAMES = ("raw", "detached", "predict", "moved", "qwen")
SPLITS = ("primary", "transfer")


def empirical(scores, clusters, draws=10000):
    groups, ix, ns = np.unique(clusters, return_inverse=True, return_counts=True)
    diffs = np.column_stack([np.bincount(ix, weights=x, minlength=len(groups)) for x in scores.T])
    g = np.random.Generator(np.random.PCG64(604227))
    obs = []
    for start in range(0, draws, 64):
        sample = g.integers(0, len(groups), (min(draws - start, 64), len(groups)))
        # Pool all rows contributed by a resampled group without using
        # the matrix of group multiplicities in the original estimator.
        m = np.column_stack([np.take(column, sample).sum(1) for column in diffs.T])
        obs.extend(100 * m / ns[sample].sum(axis=1)[:, None])
    return np.quantile(obs, [0.025, 0.975], axis=0), np.mean(diffs / ns[:, None], axis=0) * 100


def contrast(hits, m, fields, counts):
    choices = list(counts)
    assert set(choices) == {
        "detached_one-vs-qwen_one",
        "detached_one-vs-raw_one",
        "predict_one-vs-moved_one",
        "predict_one-vs-detached_one",
        *(x + "_many-vs-" + x + "_one" for x in NAMES),
    }
    scores = []
    for name in choices:
        x, y = name.split("-vs-")
        difference = hits[x][m].astype(np.int8) - hits[y][m].astype(np.int8)
        scores.append(difference)
        item = counts[name]
        assert abs(item["delta_pp"] - 100 * difference.mean()) < 1e-12
        assert (item["gain"], item["loss"]) == tuple(int((difference == a).sum()) for a in (1, -1))
    delta = 0.0
    calls = {k: True for k in choices}
    for group, values in fields.items():
        benchmarks, means = empirical(np.stack(scores, axis=1), values[m])
        for k, b, p in zip(choices, benchmarks.T, means, strict=True):
            case = counts[k][group]
            delta = max(
                delta,
                float(np.abs(b - case["interval_pp"]).max()),
                abs(float(p) - case["cluster_mean_pp"]),
            )
            calls[k] = bool(calls[k] and b[0] > 0)
    assert all(v == counts[k]["gain_supported"] for k, v in calls.items())
    assert delta < 1e-10
    return delta


def main(pin, *refs):
    start = perf_counter()
    root = data.cpu()
    if OUT.exists() or not __debug__ or sha(grade.RESULT) != pin:
        raise ValueError("Expected grade")
    record = read(grade.RESULT)
    assert sha(grade.LEDGER) == record["ledger"] and sha(Path(grade.__file__)) == record["program"]
    frozen = release.authenticate(record["freeze"])
    data.authenticate(frozen["source"], (data.NAMED, data.LENS, data.BOOK, data.QUERY))
    lookup = read(data.BANK / data.NAMED)
    assert lookup == sorted(set(lookup), key=lambda x: sha256(f"hand-gallery/{x}".encode()).digest())
    indices = {j: i for i, j in enumerate(lookup)}
    folds = sorted(lookup, key=lambda x: sha256(f"ilm-mark-1/{x}".encode()).digest())
    source = data.handwriting
    tbl = pq.read_table(source.ARCHIVE, columns=["writer_id", "character"], use_threads=False)
    truth = tbl.column("character").to_pylist()
    stamps = tbl.column("writer_id").to_pylist()
    expected = np.array(
        [ord(c) if c and len(c) == 1 and c.strip() else -1 for c in truth], dtype=np.int32
    )
    position = np.array([indices.get(v, -1) for v in expected])
    author = np.array(stamps)
    reasons = list(load_rows(source.TRUTH, record["labels"]))
    assert all(
        row["label"] == truth[j] and row["writer"] == stamps[j] and j == row["i"]
        for j, row in enumerate(reasons)
    )
    assert Counter(r["reason"] for r in reasons) == record["split"]
    ok = np.array([r["reason"] == "retain" for r in reasons])
    datafile = np.memmap(data.BANK / data.QUERY, dtype="V1024", mode="r")
    q = [bytes(row) for row in datafile]
    keep = [i for i, v in enumerate(q) if v != bytes(1024)]
    assert len(keep) == 55525
    collisions = {}
    for name, file in (
        ("training", data.printset.BANK / "fit.u8"),
        ("reference", data.BANK / data.BOOK),
    ):
        original = set(bytes(b) for b in np.memmap(file, dtype="V1024", mode="r"))
        original.discard(bytes(1024))
        collisions[name] = np.array([v in original for v in q])
        assert int((collisions[name] & ok).sum()) == record["exposure"][name]
        del original
    assert (
        int((collisions["training"] & collisions["reference"] & ok).sum()) == record["exposure"]["both"]
    )
    panels = dict(
        all=np.ones(len(ok), dtype=bool),
        primary=ok,
        excluded=~ok,
        clean=ok & ~(collisions["reference"] | collisions["training"]),
        transfer=ok & np.isin(expected, folds[:4096]),
        calibration=ok & np.isin(expected, folds[4096:6144]),
        training=ok & np.isin(expected, folds[6144:]),
        outside=ok & (position == -1),
    )
    panels.update({f"writer_{i}": ok & (author == j) for i, j in enumerate(np.unique(author[ok]), 1)})
    assert set(panels) == set(record["panels"])
    hits = {}
    checks = {}
    products = 0
    with np.load(grade.LEDGER, allow_pickle=False) as prior:
        for name, m in panels.items():
            assert np.array_equal(m, prior["retain_" + name])
            assert int(m.sum()) == record["panels"][name]["n"]
        for name, h in zip(NAMES, refs, strict=True):
            check = replay.HOME / (name + ".json")
            assert sha(check) == h
            stats = read(check)
            assert (
                stats["grade"] == pin
                and stats["program"] == sha(Path(replay.__file__))
                and stats["arm"] == name
            )
            file = replay.PRIVATE / (name + ".npz")
            assert stats["positions"] == sha(file)
            assert np.array_equal(keep, release.arrays(name, "active"))
            with np.load(file, allow_pickle=False) as cpu:
                for bank in release.banks(name):
                    arm = name + "_" + bank
                    choices = release.arrays(name, bank + "_positions")
                    host = cpu[bank]
                    changed = int(np.count_nonzero(host != choices[:, 0]))
                    p = stats["reports"][bank]
                    assert (
                        p["winner_changes"] == changed
                        and p["cpu_positions"] == sha256(host.tobytes()).hexdigest()
                    )
                    assert p["comparisons"] == len(lookup) * len(keep)
                    products += p["comparisons"]
                    answer = np.zeros((len(ok), 2), dtype=bool)
                    best = np.zeros(len(ok), dtype=bool)
                    best[keep] = position[keep] == host
                    for j, index in enumerate(keep):
                        want = position[index]
                        answer[index, 0] = want == choices[j, 0]
                        answer[index, 1] = want in choices[j]
                    assert np.array_equal(answer, prior[arm])
                    hits[arm] = answer[:, 0]
                    checks[arm] = dict(
                        winner_changes=changed,
                        host_top1_primary=int((best & ok).sum()),
                        primary_losses=int((answer[:, 0] & ~best & ok).sum()),
                        primary_gains=int((best & ~answer[:, 0] & ok).sum()),
                    )
                    for label, m in panels.items():
                        a = record["panels"][label]["arms"][arm]
                        assert [a["top1"], a["top5"]] == answer[m].sum(0).tolist()
                        if m.any():
                            totals = Counter(expected[m].tolist())
                            equal = sum(1 / totals[x] for x in expected[answer[:, 0] & m]) / len(totals)
                            assert abs(equal - a["equal_character"]) < 1e-11
            print(name, products, flush=True)
    gap = {
        name: contrast(
            hits, panels[name], dict(character=expected, writer=author), record["paired"][name]
        )
        for name in SPLITS
    }
    claim = (
        frozen["compared"]["weights"] >= 100
        and frozen["compared"]["batch"]["factor"] >= 100
        and record["paired"]["primary"]["detached_one-vs-qwen_one"]["gain_supported"]
    )
    assert claim == record["decision"]["speed_claim"]
    cost = data.receipt(root, start)
    assert cost["seconds"] < 2700 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            grade=pin,
            program=sha(Path(__file__)),
            checks=dict(zip(NAMES, refs, strict=True)),
            scores=products,
            matrices=checks,
            intervals=len(gap) * 9 * 2,
            drift_pp=gap,
            cost=cost,
        ),
    )
    print(sha(OUT), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
