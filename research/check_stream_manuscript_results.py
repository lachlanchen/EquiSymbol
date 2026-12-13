"""Re-count manuscript geometry using a dense edit grid and a linear assignment.

The scoring program found a sparse chain and bipartite matching.
This version reconstructs the image from Walsh basis bits and the local
table, and reads the original source pixels using NumPy slicing.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import sys
import time
import unicodedata

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from research import grade_stream_manuscripts as primary
from research.grade_stream_columns import equivalent
from research.emit_stream_manuscripts import PANELS, ARMS, PUB, inputs, channels
from research.stream_legend import write, sha
from research.emit_stream_inline import cpu, receipt

VERIFY = PUB / "verification-geometry.json"


def letters(t):
    return "".join(c for c in unicodedata.normalize("NFKC", t) if not c.isspace())


def edits(text, output):
    # Unbounded Python integer bit vectors, one bit per reference position.
    n = len(text)
    if not n:
        return len(output)
    symbols = defaultdict(int)
    for j, c in enumerate(text):
        symbols[c] |= 1 << j
    plus = (1 << n) - 1
    minus = 0
    top = 1 << (n - 1)
    d = n
    for c in output:
        bits = symbols[c]
        x = bits | minus
        eq = (((bits & plus) + plus) ^ plus) | bits
        up = minus | ~(eq | plus)
        dn = plus & eq
        d += int(bool(up & top)) - int(bool(dn & top))
        up = (up << 1) | 1
        minus = up & x
        plus = (dn << 1) | ~(x | up)
    return d


def grid(eligible):
    # Standard alignment recurrence. Candidate j can extend only a prefix
    # ending before both i and j.
    m, n = eligible.shape
    scores = np.zeros(n + 1, np.int32)
    for k in range(m):
        scored = np.maximum(scores[1:], scores[:-1] + eligible[k])
        scores[1:] = np.maximum.accumulate(scored)
    a, b = linear_sum_assignment(eligible.astype(np.int8), maximize=True)
    return int(scores[n]), int(eligible[a, b].sum())


def geometry(truth, boxes, report):
    # Independent corner conversion and IoU computation.
    depth = np.zeros((len(truth), len(boxes)), bool)
    if len(truth) and len(boxes):
        x, y, dx, dy = np.array(truth, dtype=np.float64).T[:, :, None]
        u, v, r, s = np.array(boxes, dtype=np.float64).T
        shared = np.maximum(np.minimum(x + dx, r) - np.maximum(x, u), 0.0) * np.maximum(
            np.minimum(y + dy, s) - np.maximum(y, v), 0.0
        )
        depth = shared / (dx * dy + (r - u) * (s - v) - shared) >= 0.50
    chain, spatial = grid(depth)
    cnt = report["counts"]
    assert chain == cnt["ordered"] == len(report["chain"])
    assert spatial == cnt["spatial"] == len(report["spatial"])
    assert cnt["labels"] == len(truth) and cnt["returned"] == len(boxes)
    assert cnt["order_cost"] == spatial - chain and cnt["edges"] == int(depth.sum())
    for name in ("chain", "spatial"):
        u = report[name]
        assert all(depth[i, j] for i, j in u)
        assert len({i for i, j in u}) == len(u) == len({j for i, j in u})
        if name == "chain":
            assert all(i < a and j < b for (i, j), (a, b) in zip(u, u[1:]))
    # Each supplied level must be an antichain. Check the whole cover.
    levels = report["cover"]
    a, b = np.nonzero(depth[:, ::-1])
    b = len(boxes) - 1 - b
    assert len(a) == len(levels) and set(levels) == set(range(chain))
    top = {}
    for i, j, k in zip(a, b, levels, strict=True):
        if k in top:
            earlier, right = top[k]
            assert earlier <= i and right >= j
        top[k] = (i, j)


def verify_record(record, answer, ref, characters, rgba, joint, alphabet):
    counts = Counter(answer["counts"])
    data = primary.location(record["transfer"]["native"]["sha"]).read_bytes()
    assert sha256(data).hexdigest() == record["transfer"]["native"]["sha"]
    restorations = equivalent(data, joint)
    boxes = [m["rect"] for m in record["marks"]]
    for part, (x, y, r, s) in zip(restorations, boxes, strict=True):
        assert part == rgba[y:s, x:r, :].tobytes()
    a, b = letters(ref), letters(record["text"])
    assert (
        edits(a, b) == counts["edits"] and len(a) == counts["reference"] and len(b) == counts["proposed"]
    )
    assert counts["exact"] == int(a == b) and counts["oov"] == sum(k not in alphabet for k in a)
    assert edits(ref, record["text"]) == counts["raw_edits"]
    assert counts["returned"] == len(batches := record["marks"]) == len(restorations)
    assert counts["empties"] == int(not batches)
    if characters is not None:
        geometry([x["bbox_px"] for x in characters], boxes, answer)
        mapping = dict(answer["chain"])
        parts = defaultdict(Counter)
        for j, item in enumerate(characters):
            raw = item["text"] or ""
            keep = j in mapping
            flags = ["all"]
            if item["uncertain"]:
                flags += ["uncertain"]
            if len(raw) != 1:
                flags += ["compound_or_absent"]
            else:
                if ord(raw) > 0xFFFF:
                    flags += ["supplementary"]
                if len(letters(raw)) == 1 and letters(raw) in alphabet:
                    flags += ["representable"]
            for q in flags:
                parts[q]["count"] += 1
                parts[q]["kept"] += int(keep)
                parts[q]["correct"] += int(keep and raw == record["text"][mapping[j]])
        for q in ["uncertain", "all", "compound_or_absent", "supplementary", "representable"]:
            assert counts[q] == parts[q]["count"]
            assert (
                counts[q + "_ordered"] == parts[q]["kept"]
                and counts[q + "_correct"] == parts[q]["correct"]
            )
    return counts


def check_panel(panel, by, geometry):
    ids = sorted(by)
    samples = np.random.default_rng(primary.SEED).choice(len(ids), size=(primary.N, len(ids)))
    values = {}
    errors = []
    for name in ARMS:
        p = panel["arms"][name]
        total = Counter()
        metrics = defaultdict(list)
        for k in ids:
            q = by[k][name]
            total.update(q)
            metrics["cer"].append(q["edits"] / q["reference"])
            if geometry:
                for mode in ("ordered", "spatial"):
                    metrics[mode + "_f1"].append(2 * q[mode] / (q["labels"] + q["returned"]))
                metrics["located_and_read"].append(q["all_correct"] / q["labels"])
        assert total == Counter(p["counts"])
        for k, obs in metrics.items():
            np.testing.assert_allclose(p["macro"][k], sum(obs) / len(obs), rtol=0, atol=1.0e-12)
        values[name] = metrics
    for arm in ARMS:
        if arm == "adapted":
            continue
        for k, z in values[arm].items():
            d = np.array(z) - values["adapted"][k]
            if k != "cer":
                d = -d
            mean = sum(d) / len(d)
            empirical = sum(d[samples[:, j]] for j in range(len(ids))) / len(ids)
            ci = np.percentile(empirical, (2.5, 97.5))
            stats = panel["relative_to"][arm][k + "_gain"]
            assert [stats[s] for s in ("wins", "ties", "losses")] == [
                int((d > 0).sum()),
                int((d == 0).sum()),
                int((d < 0).sum()),
            ]
            errors.append(max(abs(mean - stats["mean"]), float(max(abs(ci - stats["ci"])))))
    assert max(errors) <= 1e-12
    return dict(intervals=len(errors), max_absolute=max(errors))


def run(result):
    c = cpu()
    start = time.perf_counter()
    cv2.setNumThreads(1)
    assert not VERIFY.exists()
    report, rows, _ = primary.replay(result)
    frozen, records, labels = primary.truth(report["predictions"])
    alphabet = primary.vocabulary(frozen)
    joint = channels()["native"]
    grouped = {key: defaultdict(lambda: defaultdict(Counter)) for key in PANELS}
    seen = Counter()
    for i, (item, row, label, (m, b, _)) in enumerate(zip(records, rows, labels, inputs(), strict=True)):
        _, source, chars = label
        with Image.open(BytesIO(b)) as pic:
            rgba = np.asarray(pic.convert("RGBA"))
        assert row["input"] == item["input"] and m["source"] == label[0]
        for arm in ARMS:
            answer = row["answers"][arm]
            check = verify_record(item["results"][arm], answer, source, chars, rgba, joint, alphabet)
            grouped[m["split"]][m["group"]][arm].update(check)
            seen["outputs"] += 1
            seen["alignments"] += int(chars is not None)
            seen["crops"] += check["returned"]
        if not (i + 1) % 20:
            print("checked", i + 1, flush=True)
    assert seen["outputs"] == 800 and seen["alignments"] == 560 and seen["crops"] == report["decoded"]
    checks = {k: check_panel(report["panels"][k], grouped[k], k == "test") for k in PANELS}
    test = report["panels"]["test"]["relative_to"]
    ready = report["panels"]["test"]["arms"]["adapted"]["macro"]["ordered_f1"] >= 0.8 and all(
        test[a]["ordered_f1_gain"]["mean"] >= 0.02 and test[a]["ordered_f1_gain"]["wins"] >= 3
        for a in ("published", "calibrated")
    )
    external = report["panels"]["reserved"]["relative_to"]["published"]["cer_gain"]["ci"][0] > 0
    assert report["decision"]["manuscripts"] == ready and report["decision"]["ordinary_vertical"] == (
        ready and external
    )
    write(
        VERIFY,
        dict(
            result=result,
            totals=seen,
            panels=checks,
            resources=receipt(c, start),
            program=sha(__file__),
            basis=sha("research/grade_stream_columns.py"),
        ),
    )
    print("sealed", sha(VERIFY), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
