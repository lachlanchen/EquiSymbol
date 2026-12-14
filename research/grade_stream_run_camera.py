"""Recover the complete physical ink criterion from sealed answers and original boxes."""

from __future__ import annotations
from collections import Counter, defaultdict
from statistics import mean, median
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
from radial.stream_one_sign import original
from radial.stream_run_camera import plane, rectangles
from research import emit_stream_run_camera as emitted
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt

source = emitted.source
OUT = source.PUB / "result.json"
DATA = source.DIR / "grade.jsonl.gz"
ARMS = ("old", "new", "equal", "aspect")
SEED = 8123419
DRAWS = 10_000
FILES = ("research/grade_stream_run_camera.py", "tests/test_grade_stream_run_camera.py")


def intersect(b, c):
    if b is None or c is None:
        return None
    x, y, r, t = max(b[0], c[0]), max(b[1], c[1]), min(b[2], c[2]), min(b[3], c[3])
    if x < r and y < t:
        return x, y, r, t
    return None


def area(b):
    return 0 if b is None else (b[2] - b[0]) * (b[3] - b[1])


def union_iou(b, c):
    a = area(intersect(b, c))
    return a / (area(b) + area(c) - a)


def measure(mask, expected, boxes):
    """Dark pixel counts are integer. A blank reference can never pass."""

    def ink(b):
        if b is None:
            return 0
        x, y, r, t = b
        return int(mask[y:t, x:r].sum())

    references = [ink(b) for b in expected]
    count = len(boxes) == len(expected)
    if not count:
        return dict(
            n=len(boxes),
            count=False,
            complete=False,
            perfect=False,
            reference=sum(references),
            captured=0,
            foreign=0,
            iou=0.0,
            correct=0,
        )
    matrix = [[ink(intersect(b, c)) for c in expected] for b in boxes]
    own = [a[i] for i, a in enumerate(matrix)]
    wrong = [sum(a) - k for a, k in zip(matrix, own, strict=True)]
    passed = [
        bool(q and 50 * k >= 49 * q and 50 * f <= k + f)
        for k, f, q in zip(own, wrong, references, strict=True)
    ]
    return dict(
        n=len(boxes),
        count=True,
        complete=all(passed),
        perfect=all(references) and not sum(wrong) and own == references,
        reference=sum(references),
        captured=sum(own),
        foreign=sum(wrong),
        iou=mean(union_iou(b, c) for b, c in zip(expected, boxes, strict=True)),
        correct=sum(passed),
        matrix=matrix,
    )


def grade(q, output, im):
    mask = plane(im) < 186
    boxes = q["boxes"]
    v = q["vertical"]
    for i, b in enumerate(boxes):
        assert area(b) > 0 and all(intersect(b, c) is None for c in boxes[i + 1 :])
        if i:
            assert boxes[i - 1][2 + v] <= b[int(v)]
    answers = {k: (output[k]["boxes"] if k in ("old", "new") else output[k]) for k in ARMS}
    scores = {k: measure(mask, boxes, p) for k, p in answers.items()}
    same = output["old"]["mode"] == "whole"
    route = output["new"]["mode"]
    if same:
        assert route == "whole" and output["new"]["cells"] == output["old"]["cells"]
    axis = output["new"].get("axis")
    split = route == "run"
    if split:
        assert axis in (0, 1)
        cuts = tuple(b[axis + 2] for b in answers["new"][:-1])
        assert tuple(tuple(b) for b in answers["new"]) == rectangles(im.size, axis == 1, cuts)
        assert emitted.equal(im.size, len(answers["new"]), axis == 1) == answers["equal"]
    assert answers["aspect"] == emitted.aspect(im.size)
    return dict(
        **q,
        pixels=output["source"],
        scores=scores,
        split=split,
        single=same,
        orientation=int(v) == axis if split else None,
        modes={k: output[k]["mode"] for k in ("old", "new")},
        frames={k: output[k]["frames"] for k in ("old", "new")},
        runtime={k: output[k]["seconds"] for k in ("old", "new")},
    )


def evaluate(manifest, r):
    truth = load_rows(source.DATA / "bounds.jsonl.gz", manifest["files"]["bounds.jsonl.gz"])
    incoming = load_rows(emitted.DIR / "items.jsonl.gz", r["files"]["items.jsonl.gz"])
    with ZipFile(emitted.DIR / "frames.zip") as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        used = set()
        for i, ((meta, png), q, output) in enumerate(
            zip(source.inputs(emitted.PIN), truth, incoming, strict=True)
        ):
            assert meta["id"] == q["id"] == output["id"] == i
            assert meta["source"] == output["source"]
            im = original(png)
            assert list(im.size) == meta["size"]
            for k in ("old", "new"):
                emitted.verify_frames(output[k], z, im)
                used.update(output[k]["frames"])
            yield grade(q, output, im)
        assert used == set(z.namelist())


def compare(pairs):
    """Two orientations always stay together; random streams reset for each stratum."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    family = defaultdict(list)
    first = Counter()
    for q in pairs:
        d = int(q["scores"]["new"]["complete"]) - int(q["scores"]["old"]["complete"])
        family[q["source"], q["family"]].append((d, q["vertical"]))
        first[d] += 1
    by = defaultdict(list)
    for (c, _), views in family.items():
        assert sorted(v for _, v in views) == [False, True]
        by[c].append(sum(j for j, _ in views))
    if not by:
        raise ValueError("No eligible run comparison")
    samples = np.zeros(DRAWS)
    for c in sorted(by):
        data = np.array(by[c])
        # Bounded memory. Each group contributes both observations.
        for i in range(0, DRAWS, 500):
            idx = rng.integers(len(data), size=(500, len(data)))
            samples[i : i + 500] += data[idx].sum(1)
    return dict(
        n=len(pairs),
        groups=len(family),
        gains=first[1],
        losses=first[-1],
        delta=(first[1] - first[-1]) / len(pairs),
        ci=np.quantile(samples / len(pairs), [0.025, 0.975]).tolist(),
    )


def group(a):
    b = dict(
        n=len(a),
        labels=sum(len(q["boxes"]) for q in a),
        groups=len({q["family"] for q in a}),
        routes=Counter(q["modes"]["new"] for q in a),
        accepted=sum(q["split"] for q in a),
        same_direction=sum(q["orientation"] is True for q in a),
    )
    for k in ARMS:
        part = [q["scores"][k] for q in a]
        counter = {
            name: sum(r[name] for r in part)
            for name in ("count", "complete", "perfect", "correct", "reference", "captured", "foreign")
        }
        b[k] = dict(**counter, order_iou=mean(r["iou"] for r in part))
        if k in ("old", "new"):
            times = [q["runtime"][k] for q in a]
            b[k].update(median_seconds=median(times), total_seconds=sum(times))
    return b


def summarize(data):
    out = {}
    for kind in ("one", "pair", "squeezed", "long", "scan", "portfolio"):
        a = [q for q in data if q["kind"] == kind]
        b = out[kind] = group(a)
        b["collections"] = {}
        for src in sorted({q["source"] for q in a}):
            s = [q for q in a if q["source"] == src]
            b["collections"][src] = group(s)
        if kind in ("pair", "squeezed", "long"):
            b["paired"] = compare(a)
        if kind == "portfolio":
            b["first"] = group([q for q in a if q["index"] < 8 and not q["vertical"]])
        if kind == "long":
            b["lengths"] = {str(j): group([q for q in a if len(q["boxes"]) == j]) for j in range(3, 9)}
        accepted = [q for q in a if q["split"]]
        if accepted:
            b["on_accepted"] = group(accepted)
        b["specimens"] = {}
        for label, f in {
            "gain": lambda q: q["scores"]["new"]["complete"] and not q["scores"]["old"]["complete"],
            "loss": lambda q: q["scores"]["old"]["complete"] and not q["scores"]["new"]["complete"],
            "first_wrong": lambda q: not q["scores"]["new"]["complete"],
            "first_correct": lambda q: q["scores"]["new"]["complete"],
        }.items():
            q = next((q for q in a if f(q)), None)
            if q:
                b["specimens"][label] = dict(
                    id=q["id"], source=q["pixels"], old=q["frames"]["old"], new=q["frames"]["new"]
                )
    return out


def stable(manifest, r):
    listed = load_rows(source.DATA / "controls.jsonl.gz", manifest["files"]["controls.jsonl.gz"])
    answered = load_rows(emitted.DIR / "pages.jsonl.gz", r["files"]["pages.jsonl.gz"])
    observations = defaultdict(Counter)
    for rank, (a, v) in enumerate(zip(listed, answered, strict=True)):
        assert v["id"] == rank and all(v[k] == a[k] for k in a)
        part = observations[v["origin"]]
        part["n"] += 1
        part["kept"] += int(v["kept"])
        part["trigger"] += int(v["proposed"] > 0)
    assert {k: g["n"] for k, g in observations.items()} == {"paragraph": 490, "book": 956, "page": 312}
    return observations


def checked(summaries, checks, data):
    p = summaries["pair"]
    q = summaries["long"]
    return {
        **{k: summaries[k]["paired"]["ci"][0] > 0 for k in ("pair", "squeezed", "long")},
        "native": p["new"]["complete"] * 10 >= 9 * p["n"],
        "variable": q["new"]["complete"] * 100 >= 65 * q["n"],
        "aspect": q["new"]["complete"] >= q["aspect"]["complete"],
        "whole": all(not r["single"] or r["modes"]["new"] == "whole" for r in data),
        "pages": not sum(v["trigger"] for v in checks.values()),
        "accepted_reconstructed": all(q["frames"]["new"] for q in data if q["split"]),
    }


def main(pin):
    start = perf_counter()
    cg = cpu()
    r = emitted.check(pin)
    manifest = source.restore(emitted.PIN)
    if OUT.exists() or DATA.exists():
        raise FileExistsError("Never replace a completed scoring run")
    data = list(evaluate(manifest, r))
    assert len(data) == manifest["cases"]
    assert Counter(q["kind"] + "/" + q["source"] for q in data) == manifest["categories"]
    results = summarize(data)
    stability = stable(manifest, r)
    checks = checked(results, stability, data)
    h = save_rows(DATA, data)
    assert emitted.check(pin) == r
    rec = dict(
        checks=checks,
        eligible=all(checks.values()),
        results=results,
        pages=dict(stability),
        action="automatic" if all(checks.values()) else "comparison",
        ledger=h,
        source=emitted.PIN,
        freeze=pin,
        fit=r["bindings"]["model"],
        assets={f: sha(f) for f in FILES},
        draws=DRAWS,
        seed=SEED,
        verified_frames=sum(q["split"] for q in data),
        cost=receipt(cg, start),
    )
    write(OUT, rec)
    print(OUT, sha(OUT), checks)


if __name__ == "__main__":
    main(*sys.argv[1:])
