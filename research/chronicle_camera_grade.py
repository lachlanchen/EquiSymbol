"""Group the sealed optical decisions by historical family and source only here."""

from __future__ import annotations
from collections import defaultdict, Counter
import gzip
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from research import chronicle_camera_scores as capture
from research import chronicle_camera_data as data
from research import chronicle_sources as src
from radial.stream_shelf import file_hash

METHODS = capture.METHODS
RESULT = data.PUBLIC / "result.json"
ITEMS = data.LOCAL / "decisions.jsonl.gz"
CAL = data.PUBLIC / "thresholds.json"
OUTCOMES = ("top", "top5", "accepted", "correct", "wrong", "abstained", "tie")


def cutoff(rows, values):
    negatives = defaultdict(list)
    for x, score in zip(rows, values, strict=True):
        if x.get("calibration"):
            assert x["goal"] is None
            negatives[x["family"]].append(float(score))
    assert all(len(v) == 2 for v in negatives.values())
    ordered = sorted(max(v) for v in negatives.values())
    n = len(ordered)
    rank = (975 * (n + 1) + 999) // 1000
    assert rank == math.ceil((n + 1) * 0.975)
    return dict(families=n, rank=rank, threshold=ordered[rank - 1] if rank <= n else None)


def decisions(raw, threshold, items, roster):
    accepted = raw["value"] > (math.inf if threshold is None else threshold)
    accepted &= raw["margin"] > 0
    ref = np.repeat(np.arange(len(roster["board"])), list(map(len, roster["board"])))
    actual = [p for row in roster["board"] for p in row]
    assert np.array_equal(ref[raw["source"]], raw["top"][:, 0])
    assert np.array_equal(raw["value"], np.minimum(raw["similarity"][:, 0], 5 * raw["margin"]))
    for i, x in enumerate(items):
        label = x["goal"]
        top = raw["top"][i].tolist()
        assert len(top) == len(set(top)) == 5
        selected = bool(accepted[i])
        ok = top[0] == label
        yield dict(
            top=ok,
            top5=label in top,
            accepted=selected,
            correct=selected and ok,
            wrong=selected and not ok,
            abstained=not selected,
            tie=bool(raw["margin"][i] == 0),
            nearest=top[0],
            picture=actual[raw["source"][i]],
            value=float(raw["value"][i]),
        )


def calibrate(data_rows, scores, roster):
    grades = {}
    limits = {}
    for name in METHODS:
        result = scores[name]
        limits[name] = cutoff(data_rows, result["value"])
        grades[name] = list(decisions(result, limits[name]["threshold"], data_rows, roster))
    rows = []
    for i, row in enumerate(data_rows):
        if row.get("calibration"):
            continue
        rows.append(
            dict(
                **row,
                obs=roster["observations"][i],
                index=i,
                grades={name: grades[name][i] for name in METHODS},
            )
        )
    return rows, limits


def groups(rows):
    grouped = defaultdict(list)
    for row in rows:
        k = row["group"]
        grouped[k].append(row)
        if k == "other":
            grouped[
                "address_identical" if row["same"] else "near" if row["near"] else "different"
            ].append(row)
            for group in (row["stage"], row["source"], row["source"] + "-" + row["stage"]):
                grouped["other/" + group].append(row)
                if not (row["same"] or row["near"]):
                    grouped["different/" + group].append(row)
    return grouped


def paired(matrix):
    n = len(matrix)
    if not n:
        raise ValueError("Need at least one family")
    rng = np.random.default_rng(813475)
    # Repeated draws of family indices. Form counts first to bound memory.
    draws = np.empty((10000, matrix.shape[1]))
    for start in range(0, 10000, 100):
        batches = rng.integers(0, n, (100, n))
        freq = np.bincount((batches + n * np.arange(100)[:, None]).ravel(), minlength=n * 100).reshape(
            100, n
        )
        draws[start : start + 100] = (freq @ matrix) / n
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    center = matrix.mean(0)
    return [
        dict(rate=float(c), ci=[float(lo_val), float(h)])
        for c, lo_val, h in zip(center, lo, hi, strict=True)
    ]


def aggregate(rows, *, interval=True, unknown=False):
    clusters = defaultdict(list)
    for i, x in enumerate(rows):
        clusters[x["family"]].append(i)
    result = dict(n=len(rows), families=len(clusters))
    values = {}
    for name in METHODS:
        v = np.asarray([[x["grades"][name][k] for k in OUTCOMES] for x in rows], dtype=np.int32)
        if unknown:
            v = np.stack([np.any(v[ii], axis=0) for ii in clusters.values()]).astype(np.int32)
            means = v.astype(np.float64)
        else:
            means = np.stack([v[ii].mean(0) for ii in clusters.values()])
        result[name] = dict(
            totals=dict(zip(OUTCOMES, v.sum(0).tolist())),
            equal=dict(zip(OUTCOMES, means.mean(0).tolist())),
        )
        values[name] = means
    if interval:
        names = list(METHODS) + ["compact-central", "compact-full"]
        for key in names[-2:]:
            values[key] = values["compact"] - values[key.split("-")[1]]
        matrix = np.concatenate(list(values.values()), axis=1)
        vals = paired(matrix)
        for i, name in enumerate(names):
            result.setdefault(name, {})["intervals"] = dict(
                zip(OUTCOMES, vals[i * len(OUTCOMES) : (i + 1) * len(OUTCOMES)])
            )
    return result


def report(rows):
    subsets = groups(rows)
    each = {k: aggregate(items, interval="/" not in k) for k, items in subsets.items()}
    negative = subsets["missing_title"] + subsets["missing_art"]
    assert all(v == 2 for v in Counter(x["family"] for x in negative).values())
    # Family-wise error is at least one accepted negative.
    family = aggregate(negative, unknown=True)
    family = {k: family[k] for k in ("families",)} | {
        k: dict(wrong=family[k]["totals"]["wrong"], interval=family[k]["intervals"]["wrong"])
        for k in METHODS
    }
    verdict = {}
    for m in METHODS:
        closed = family["families"] >= 100 and family[m]["interval"]["rate"] <= 0.05
        historical = (
            each.get("different", {}).get("families", 0) >= 100
            and each["different"][m]["equal"]["correct"] >= 0.5
            and each["different"][m]["totals"]["correct"] / each["different"]["n"] >= 0.5
        )
        recap = all(
            each[group][m]["equal"]["correct"] >= 0.9 for group in ("title_recapture", "art_recapture")
        )
        verdict[m] = dict(missing=closed, recapture=closed and recap, different=closed and historical)
    return dict(groups=each, absent=family, decision=verdict)


def run(pin):
    t = perf_counter()
    if not __debug__ or any(f.exists() for f in (RESULT, CAL, ITEMS)):
        raise ValueError("Expected fresh review")
    data.corp.assert_hash(capture.SEAL, pin)
    signed = src.unpack(capture.SEAL)
    for name, stamp in signed["files"].items():
        data.corp.assert_hash(capture.OUTPUT / name, stamp)
    assert capture.methods() == signed["sources"]
    roster, truth = data.frozen(signed["source"], targets=True)
    scores = {}
    for k in METHODS:
        with np.load(capture.OUTPUT / (k + ".npz"), allow_pickle=False) as z:
            scores[k] = dict(z)
    rows, limits = calibrate(truth["queries"], scores, roster)
    src.save(CAL, dict(freeze=pin, methods=limits))
    out = report(rows)
    with gzip.GzipFile(str(ITEMS), "xb", mtime=0) as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")).encode() + b"\n")
    src.save(
        RESULT,
        dict(
            **out,
            freeze=pin,
            cutoffs=file_hash(CAL),
            ledger=file_hash(ITEMS),
            script=file_hash(Path(__file__)),
            seconds=perf_counter() - t,
        ),
    )
    print("verified", file_hash(RESULT), out["decision"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
