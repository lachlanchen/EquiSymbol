"""Independent one-run enumeration on precisely the first inspected crops."""

from __future__ import annotations
from itertools import islice
import sys
import time

import numpy as np
import torch
from scipy.special import softmax, expit

from .calibrate_stream_columns import (
    ROSTER,
    PUBLIC,
    inputs,
    load_camera,
    verify_selection,
    TUNING,
    load_rows,
    detector,
    Policy,
    image_from,
    positions,
    deink,
    cpu,
    sha,
    write,
    receipt,
)
from radial.stream_print_columns import crops
from radial.stream_single_ctc import winner


def manual(features, weights, views):
    """Use all children at once and sum every nonempty interval, in NumPy."""
    a, b, c = (x.detach().numpy().astype("d") for x in features)
    table = weights.detach().numpy().astype("d")
    groups, size, rank = table.shape
    t = a.shape[1]
    pred = []
    for start in range(0, len(a), views):
        ix = slice(start, start + views)
        blank = expit(a[ix])
        group = expit(-a[ix])[..., None] * softmax(b[ix], axis=2)
        raw = c[ix] @ table.reshape((-1, rank)).T
        letters = softmax(raw.reshape(views, t, groups, size), axis=3) * group[..., None]
        total = np.zeros((views, groups, size), dtype="d")
        before = np.ones(views)
        for first in range(t):
            cur = before[:, None, None]
            for last in range(first, t):
                cur = cur * letters[:, last]
                after = blank[:, last + 1 :].prod(axis=1)
                total += cur * after[:, None, None]
            before *= blank[:, first]
        mean = total.mean(axis=0).ravel()
        k = int(np.argmax(mean))
        mean_without = mean.copy()
        mean_without[k] = 0.0
        pred.append((k, float(mean[k]), float(mean_without.max())))
    return pred


@torch.inference_mode()
def run(pin):
    begin = time.perf_counter()
    cg = cpu()
    path = PUBLIC / "enumeration.json"
    if path.exists():
        raise FileExistsError(path)
    manifest = verify_selection(pin)
    arm = manifest["best"]
    model = load_camera()
    time_sum = dict(sparse=0.0, dense=0.0, manual=0.0, feature=0.0)
    records = []
    gap, violations, drift = 0, 0, 0.0
    previous = [r for r in load_rows(TUNING, manifest["private"]) if r["arm"] == arm]
    try:
        rule = Policy(**manifest["policies"][arm])
        layer = detector(model, manifest["fit"], rule)
        line = layer.reader.line
        m = len(rule.views)
        for x, raw in islice(inputs(ROSTER, "dev"), 4):
            orig = previous[x["ordinal"]]
            im = image_from(raw)
            ink = deink(im)
            boxes = positions(layer.propose(im), im.size, rule)
            assert x["image"] == orig["image"] and [list(i.rect) for i in boxes] == [
                b["rect"] for b in orig["boxes"]
            ]
            boxes = boxes[: 512 - len(records)]
            if not boxes:
                continue
            for i in range(0, len(boxes), 36):
                start = time.perf_counter()
                sample = crops(ink, boxes[i : i + 36], rule.views)
                n = len(sample)
                vals = line.optical_features(
                    torch.from_numpy(sample).flatten(0, 1).contiguous(memory_format=torch.channels_last)
                )
                time_sum["feature"] += time.perf_counter() - start
                result = {}
                arms = ("sparse", "dense") if (len(records) // 36) % 2 == 0 else ("dense", "sparse")
                for method in arms:
                    start = time.perf_counter()
                    result[method] = winner(vals, line.weight, m, all_groups=method == "dense")
                    time_sum[method] += time.perf_counter() - start
                start = time.perf_counter()
                expanded = manual(vals, line.weight, m)
                time_sum["manual"] += time.perf_counter() - start
                thin, full = result["sparse"], result["dense"]
                assert len(expanded) == len(thin.indices) == len(full.indices) == n
                for j, (index, prob, second) in enumerate(expanded):
                    current = orig["decoded"][i + j]
                    if len({index, int(thin.indices[j]), int(full.indices[j]), current[0]}) != 1:
                        gap += 1
                    if second > float(thin.runner_up[j]) + 1e-12:
                        violations += 1
                    drift = max(
                        drift,
                        abs(float(thin.probability[j]) - prob),
                        abs(float(full.probability[j]) - prob),
                    )
                    records.append(
                        dict(
                            index=index,
                            prob=prob,
                            opened=int(thin.opened[j]),
                            second=second,
                            earlier=abs(current[1] - prob),
                        )
                    )
            print(x["ordinal"], len(records), gap, violations, drift, flush=True)
            if len(records) == 512:
                break
        total = line.weight.shape[0]
        bands = sum(r["opened"] for r in records)
        expected = len(records) * total
        n = len(records)
        assert n >= 100
        result = dict(
            selection=pin,
            arm=arm,
            input="First four development pages, at most 512 accepted cells",
            samples=n,
            views=m,
            possible_groups=expected,
            opened=bands,
            group_fraction=bands / expected,
            forward_times=time_sum,
            range=[min(r["opened"] for r in records), max(r["opened"] for r in records)],
            minimum_gap=min(r["prob"] - r["second"] for r in records),
            max_batching_effect=max(r["earlier"] for r in records),
            mismatches=gap,
            bad_runner_up=violations,
            probability_error=drift,
            pass_all=bool(gap == violations == 0 and drift < 1e-8),
            code=sha(__file__),
            cost=receipt(cg, begin),
        )
    finally:
        model.close()
    write(path, result)
    print(sha(path), result)
    assert result["pass_all"]


if __name__ == "__main__":
    run(sys.argv[1])
