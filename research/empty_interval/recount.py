"""Replay answers as position-preserving bitmap stamps and resample whole families."""

from collections import Counter
import math
import sys
import zipfile
import numpy as np
from PIL import Image
from research.ink_span.recount import stamp
from . import grade, study as n, write
from .study import s, c


def targets(row, page, marks):
    if row["absent"] or page is None:
        return set()
    answers = set()
    for lo, end in row["sites"]:
        use = [m for m in marks if m.role == 1 and lo <= m.offset < end]
        if not 0 < len(use) <= 128:
            continue
        layer = Image.new("L", page.size, 255)
        for m in use:
            layer.paste(page.crop(m.box).convert("L"), m.box)
        answers.add(c.digest(layer.tobytes()))
    return answers


def cutoff(records, name):
    # One pass over the sorted ties. Unreadable sheets still contribute to N.
    ys = sorted(
        (r["scores"][name], negative, hit)
        for r, negative, hit in records
        if r["answer"]["status"] == "complete"
    )
    n = sum(k for _, k, _ in records)
    p = len(records) - n
    x = sum(r for _, _, r in ys)
    y = 0
    options = [(x * n, x, -math.nextafter(ys[0][0], -math.inf))]
    for i, (v, neg, ok) in enumerate(ys):
        x -= int(ok)
        y += int(neg)
        if i + 1 == len(ys) or ys[i + 1][0] != v:
            options.append((x * n + y * p, x, -v))
    return -max(options)[2]


def status(record, arm, settings):
    state = record["answer"]["status"]
    if state != "complete" or arm in ("original", "always"):
        return state
    score = record["scores"]["confidence" if arm == "confidence" else "empty"]
    return "empty" if score <= settings.get(arm, 0.0) else "complete"


def replay(vision, rows, checks):
    file, z = write.artifacts(vision["stage"])
    payload = c.consume(file, vision["ledger"])
    items = []
    cal = vision["split"] == "calibration"
    with zipfile.ZipFile(c.check(z, vision["pixels"])) as store:
        for reader in ("new",) if cal else ("original", "new"):
            for j, (key, page, marks) in enumerate(write.photos(rows)):
                r = next(payload)
                assert r["model"] == reader and all(r[k] == v for k, v in key.items())
                row = rows[j // 2]
                truth = targets(row, page, marks)
                stamp_hash = (
                    stamp(r["answer"], store, page.size) if page is not None else None
                )
                ok = stamp_hash in truth
                assert not ok or not row["absent"]
                items.append((r, row["absent"], ok))
                checks[vision["split"] + "_calls"] += 1
                checks[vision["split"] + "_marks"] += stamp_hash is not None
                checks[vision["split"] + "_correct"] += ok
        assert next(payload, None) is None
    return items


def tally(observations, rows, results, settings):
    g = list(dict.fromkeys(r["group"] for r in rows))
    ids = np.array([g.index(r["group"]) for r in rows])
    modes = n.ARMS
    j = len(rows)
    assert len(observations) == 4 * j
    absent = np.asarray([r["absent"] for r in rows], bool)
    counts = np.zeros((len(g), 2 + 2 * len(modes)), np.int32)
    np.add.at(counts[:, 0], ids, ~absent)
    np.add.at(counts[:, 1], ids, absent)
    for offset, k in enumerate(modes):
        subset = observations[: j * 2] if k == "original" else observations[j * 2 :]
        acc = []
        issued = []
        total = invalid = right = 0
        for r, neg, ok in subset:
            output = status(r, k, settings)
            assert output == r["actions"][k]
            acc.append(output == "empty" if neg else ok and output == "complete")
            issued.append(output == "complete")
            total += int(issued[-1])
            right += int(issued[-1] and ok)
            invalid += int(output not in ("complete", "empty"))
        good = np.asarray(acc, bool).reshape(j, 2).all(1)
        a = results["metrics"][k]
        assert a["invalid"] == invalid and a["right"] == right and a["issued"] == total
        assert a["covered_both"] == np.array(issued, bool).reshape(j, 2).all(1).sum()
        assert a["positive"] == (~absent).sum() and a["negative"] == absent.sum()
        assert a["exact"] == sum(good & ~absent) and a["refused"] == sum(good & absent)
        np.add.at(counts[:, 2 + 2 * offset], ids, good & ~absent)
        np.add.at(counts[:, 3 + 2 * offset], ids, good & absent)
    rng = np.random.default_rng(20270106)
    runs = []
    for _ in range(100):
        selectors = rng.choice(len(g), size=(100, len(g)), replace=True)
        z = counts[selectors].sum(1)
        v = z[:, 2:].reshape(100, len(modes), 2) / z[:, :2][:, None, :]
        runs.append(np.concatenate([v, v.mean(2)[:, :, None]], axis=2))
    test = np.concatenate(runs)
    checked = 0
    for key, detail in results["contrasts"].items():
        p, m = key.split("_minus_")
        changes = test[:, modes.index(p)] - test[:, modes.index(m)]
        ends = np.percentile(changes, [2.5, 97.5], axis=0)
        for i, member in enumerate(
            ("positive_accuracy", "negative_accuracy", "balanced")
        ):
            assert np.max(abs(ends[:, i] - detail[member]["interval"])) < 1.0e-13
            checked += 1
    assert checked == 18
    return checked


def main(pin):
    t, b = n.begin(
        "recount",
        n.R / "recount.py",
        n.R / "grade.py",
        s.R / "recount.py",
        n.path("result"),
    )
    report = n.read("result", pin)
    vision, rows = grade.references(report["closed"])
    policy = n.read("thresholds", vision["policy"])
    earlier = n.read("pictures", policy["pictures"])
    checks = Counter()
    cal = replay(
        earlier, write.book("calibration", n.read("roster", earlier["roster"])), checks
    )
    settings = {k: cutoff(cal, k) for k in ("empty", "confidence")}
    assert settings == policy["thresholds"] == vision["thresholds"]
    observations = replay(vision, rows, checks)
    m = tally(observations, rows, report["primary"], settings)
    print("geometry", checks, m, "intervals", flush=True)
    n.emit(
        "recount",
        t,
        b,
        result=pin,
        thresholds=settings,
        counts=dict(checks),
        intervals=m,
        matched=True,
        qualified=report["qualified"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
