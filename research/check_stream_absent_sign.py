"""Reconstruct all nominal and missing outcomes from the packed visual directions."""

from __future__ import annotations

import hashlib
import sys
from time import perf_counter
from collections import defaultdict
import numpy as np
import math

from research.stream_open_sign_data import OUT, LOCAL, read, sha, write, TARGET
from research.stream_heritage import roster
from research import emit_stream_open_sign as e
from research.emit_stream_inline import cpu, receipt

DEST = OUT / "absence"
RECORDS = LOCAL / "absence"
NAMES = ("fixed", "relative", "absolute", "keep")


def table(part):
    norm = dict(np.load(e.BASE))
    abc = read(TARGET / "alphabet.json")
    ids = {abc[j]: i for i, j in enumerate(norm["classes"])}
    chosen = [
        i
        for i, c in enumerate(norm["classes"])
        if int(hashlib.sha256(("open-sign/843001/" + abc[c]).encode()).hexdigest(), 16) % 5 == 0
    ]
    assert set(chosen) == set(np.flatnonzero(norm["novel"]))
    blocks = [chosen[i : i + 32] for i in range(0, len(chosen), 32)]
    if len(blocks[-1]) < 16:
        v = blocks[-2] + blocks[-1]
        half = (len(v) + 1) // 2
        blocks[-2:] = [v[:half], v[half:]]
    ordered = sorted(
        enumerate(blocks),
        key=lambda item: hashlib.sha256(b"absence/962101/" + str(item[0]).encode()).hexdigest(),
    )
    galleries = [g for i, (_, g) in enumerate(ordered) if i % 2 == (part == "test")]
    parent = {c: j for j, b in enumerate(galleries) for c in b}
    truth = [ids.get(case["c"], -1) for case in roster(part)]
    questions = [idx for idx, c in enumerate(truth) if c in parent]
    empty = [idx for idx, c in enumerate(truth) if c < 0]
    return galleries, parent, truth, questions, empty


def recover(blob):
    bits = np.unpackbits(blob.reshape((-1, 48)), axis=1, bitorder="little")
    points = 2 * bits[:, :128].astype(np.float32) + 4 * bits[:, 128:256] + 8 * bits[:, 256:] - 7
    return points / np.sqrt((points * points).sum(axis=1))[:, None]


def group(scenario, q, y, galleries, parent):
    if scenario == "missing":
        i = q % len(galleries)
        return [(i, "missing", galleries[i])]
    i = parent[y]
    if scenario == "hard":
        return [(j, "hard", g) for j, g in enumerate(galleries) if j != i]
    j = (i + 1) % len(galleries)
    a, b = galleries[i], galleries[j]
    if scenario.isdigit():
        k = int(scenario)
        start = (a.index(y) - q % k) % len(a)
        idx = q % len(b)
        a = (a + a)[start : start + k]
        b = (b + b)[idx : idx + k]
    return [(i, "own", a), (j, "next", b)]


def measure(q, y, entry, parent, z, matrix):
    lib, role, ids = entry
    direction = z[q] / np.sqrt(np.sum(z[q] ** 2))
    logits = matrix[ids] @ direction
    order = sorted(range(len(logits)), key=lambda k: -logits[k])
    slot = order[0]
    denom = math.fsum(math.exp(36 * float(v)) for v in logits)
    win = float(logits[slot])
    rel = math.exp(36 * win) / denom
    return dict(
        row=q,
        group=parent.get(y, lib),
        role=role,
        library=lib,
        count=len(ids),
        target=y,
        best=ids[slot],
        slot=slot,
        rank=order.index(ids.index(y)) + 1 if y in ids else None,
        similarity=win,
        relative=rel,
        second=float(logits[order[1]]),
    )


def verify_records(part, block, summary):
    galleries, parent, truth, questions, missing = table(part)
    labels = {truth[q] for q in questions}
    assert summary == dict(
        queries=len(questions),
        labels=len(labels),
        active=len({parent[g] for g in labels}),
        banks=len(galleries),
        slots=len(parent),
        sizes=sorted(set(map(len, galleries))),
    )
    stored = np.load(LOCAL / "ordinary-dictionary.npz")
    z = np.load(LOCAL / ("ordinary-" + part + ".npz"))["z"]
    delta = 0
    for name, records in block.items():
        data = recover(stored["packed1" if name == "one" else "packed5"])
        k = 0
        for i in missing if name == "missing" else questions:
            y = truth[i]
            opts = [measure(i, y, s, parent, z, data) for s in group(name, i, y, galleries, parent)]
            if name == "hard":
                opts = [max(opts, key=lambda r: r["similarity"])]
            for r in opts:
                saved = records[k]
                delta = max(delta, abs(saved["relative"] - r["relative"]))
                r["relative"] = saved["relative"]
                assert saved == r
                k += 1
        assert len(records) == k
    assert delta <= 5.0e-14
    return delta


def verify_cutoffs(rows, fitted):
    b = fitted["offset"]
    # Derivative of the balanced binary log loss, integrated over known positions.
    unknown = []
    for r in rows:
        a = math.exp(36 * (r["similarity"] - b))
        unknown.append(r["count"] / (r["count"] + a / r["relative"]))
    assert abs(math.fsum(unknown) - len(rows) / 2) < 1e-9
    cut = fitted["cutoffs"]
    for method in NAMES[1:]:
        results = defaultdict(list)
        for r in rows:
            if r["similarity"] > r["second"]:
                results[score(r, method, b)].append(r)
        ranking = []
        hits = called = fp = 0
        for v in sorted(results, reverse=True):
            for case in results[v]:
                called += 1
                fp += int(case["role"] == "next")
                hits += int(case["target"] == case["best"])
            if hits / called >= 0.92 and (2 * fp / len(rows)) <= 0.04:
                ranking.append((hits, hits - called, v))
        assert cut[method] == (max(ranking)[2] if ranking else None)


def score(r, name, b):
    if name == "absolute":
        return r["similarity"]
    if name == "keep":
        return 1 / (1 / r["relative"] + r["count"] * math.exp((b - r["similarity"]) * 36))
    return r["relative"]


def check(rows, fitted, counts):
    trials = defaultdict(lambda: np.zeros(9, np.int64))
    assert counts["rows"] == len(rows)
    assert counts["ties"] == sum(r["similarity"] == r["second"] for r in rows)
    assert counts["nearest"] == sum(r["rank"] == 1 for r in rows)
    assert counts["first_five"] == sum((r["rank"] or 999) <= 5 for r in rows)
    for j, m in enumerate(NAMES):
        hit = negative = wrong = 0
        th = fitted["cutoffs"][m]
        for r in rows:
            g = trials[r["group"]]
            unseen = r["role"] != "own"
            if j == 0:
                g[0] += int(not unseen)
            match = (
                th is not None and r["similarity"] > r["second"] and score(r, m, fitted["offset"]) >= th
            )
            if match:
                if unseen:
                    negative += 1
                    g[2 * j + 2] += 1
                elif r["rank"] == 1:
                    hit += 1
                    g[2 * j + 1] += 1
                else:
                    wrong += 1
        n = sum(r["role"] == "own" for r in rows)
        a = len(rows) - n
        k = hit + negative + wrong
        den = (hit + wrong) * a + 9 * negative * n
        assert counts["methods"][m] == dict(
            present=n,
            absent=a,
            accepted=k,
            declined=len(rows) - k,
            correct=hit,
            mistaken=wrong,
            false=negative,
            retained_when_absent=a - negative,
            precision=hit / k if k else None,
            substituted_when_absent=negative / a if a else None,
            correct_rate=hit / n if n else None,
            precision_low_prevalence=hit * a / den if den else None,
        )
    return np.array([v for _, v in sorted(trials.items())])


def intervals(a, proof):
    n = len(a)
    random = np.random.Generator(np.random.PCG64(962102))
    count = random.integers(0, n, 10000 * n)
    weights = np.bincount(count + n * np.repeat(np.arange(10000), n), minlength=n * 10000).reshape(
        10000, n
    )
    t = weights @ a
    total = a.sum(0)
    for j, m in enumerate(NAMES[:3]):
        for k, c in enumerate(("correct", "false")):
            vector = (t[:, 7 + k] - t[:, 1 + 2 * j + k]) / t[:, 0]
            difference = total[7 + k] - total[1 + 2 * j + k]
            assert proof["effects"][m][c] == dict(
                net=difference,
                gain=difference / total[0],
                limits=np.quantile(vector, [0.025, 0.975]).tolist(),
            )
        q = proof["main"]["methods"]["keep"]
        yes = (
            (q["precision"] or 0) >= 0.9
            and q["substituted_when_absent"] <= 0.05
            and q["correct_rate"] >= 0.4
        )
        wins = (
            proof["effects"][m]["correct"]["limits"][0] > 0
            and proof["effects"][m]["false"]["gain"] <= 0.01
        )
        assert (yes and wins) == proof["qualified"][m]


def run(pin):
    start = perf_counter()
    cg = cpu()
    dest = DEST / "recount.json"
    assert __debug__ and sha(DEST / "result.json") == pin and not dest.exists()
    evidence = read(DEST / "result.json")
    assert sha(DEST / "fit.json") == evidence["calibration"]
    fitted = read(DEST / "fit.json")
    assert fitted["bindings"] == evidence["bindings"]
    assert all(
        sha(DEST / "design.md" if key == "protocol" else key) == v
        for key, v in fitted["bindings"].items()
    )
    assert fitted["choice"] == evidence["choice"] == sha(e.FIRST)
    assert fitted["cutoffs"] == evidence["cutoffs"] and fitted["offset"] == evidence["offset"]
    assert fitted["cutoffs"]["fixed"] == read(e.FIRST)["measurements"]["ordinary"]["local"]["threshold"]
    assert evidence["previous"] == sha(OUT / "result.json")
    metrics = {}
    for part, proof in [("dev", fitted), ("test", evidence)]:
        e.evidence(
            "initial" if part == "dev" else "test",
            read(e.FIRST if part == "dev" else OUT / "result.json")["states"],
        )
        p = RECORDS / (part + ".json")
        assert sha(p) == proof["ledger"]
        saved = read(p)
        drift = verify_records(part, saved, proof["selection"])
        a = check(saved["main"], fitted, proof["main"])
        if part == "dev":
            verify_cutoffs(saved["main"], fitted)
            assert set(saved) == {"main"}
        else:
            intervals(a, proof)
            assert set(saved) == {"main", "one", "2", "4", "8", "16", "hard", "missing"}
            for s in saved:
                if s != "main":
                    check(saved[s], fitted, proof["secondary"][s])
        metrics[part] = dict(
            comparisons=sum(len(s) for s in saved.values()), maximum_probability_error=drift
        )
    write(
        dest,
        dict(
            result=pin,
            implementation=sha(__file__),
            metrics=metrics,
            intervals=6,
            cost=receipt(cg, start),
        ),
    )
    print(sha(dest), metrics)


if __name__ == "__main__":
    run(*sys.argv[1:])
