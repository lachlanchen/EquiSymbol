"""Pair questions before resampling. No grade can change the inputs, cuts or answers."""

from __future__ import annotations

import sys
from time import perf_counter
from itertools import product
from statistics import median

import numpy as np

from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt
from . import sources, emit, verify

OUTPUT = sources.PUBLIC / "result.json"
PRIVATE = sources.PRIVATE / "grades.gz"
SEED = 8127205
DRAWS = 10000
CONTRASTS = (
    ("predict", "direct"),
    ("predict", "displaced"),
    ("direct", "more"),
    ("direct", "pages"),
    ("predict", "pages"),
)


def score(row, spans, visible):
    if row["failed"]:
        return False, False
    selected = set(row["sites"])
    strict = any(selected == set(range(a, b)) for a, b in spans)
    if row["view"] == "glyph":
        return strict, strict
    ink = selected & visible
    hit = bool(ink) and any(ink == (set(range(a, b)) & visible) for a, b in spans)
    return hit, strict


def join(observation, target, request):
    for k in "key", "id":
        assert request[k] == observation[k] == target[k]
    visible = set(observation["visible"])
    assert visible == {i for i, c in enumerate(request["passage"]) if not c.isspace()}
    answers = target["targets"]
    assert len(answers) == 2 and all(answers)
    for group in answers:
        assert all(
            0 <= a < b <= len(request["passage"]) and b - a <= 96 and set(range(a, b)) & visible
            for a, b in group
        )
    rows = []
    for out in observation["rows"]:
        exact, strict = score(out, answers[out["slot"]], visible)
        assert not strict or exact
        rows.append(dict(**out, exact=exact, strict=strict))
    return observation | {"rows": rows}


def interval(samples):
    return np.percentile(samples, [2.5, 97.5]).tolist()


def draws(n, seed, reps):
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(n, size=(reps, n))


def arm_data(docs, view, arm):
    counts = []
    for d in docs:
        rows = [x for x in d["rows"] if x["view"] == view and x["model"] == arm]
        assert [(x["slot"], x["question"]) for x in rows] == list(product(range(2), emit.ASK))
        counts.append(rows)
    return counts


def measure(docs, view, arm, which):
    marks = arm_data(docs, view, arm)

    def binary(field):
        return np.array([[int(x[field]) for x in cases] for cases in marks], dtype=np.int8)

    yes = binary("exact")
    y = yes[:, 0::2]
    no = yes[:, 1::2]
    exact = binary("strict")[:, 0::2]
    both = y[:, 0] * y[:, 1]
    diff = (y - no).mean(1)
    direct = [r for case in marks for r in case[::2]]
    costs = [r["ns"] for r in direct if not r["failed"]]
    camera = sum(d["camera_ns"] for d in docs) if view == "image" else 0
    successes = y.mean(1)
    changes = sum(r[0].get("sites") != r[2].get("sites") for r in marks)
    result = dict(
        n=int(y.size),
        exact=int(y.sum()),
        fraction=float(y.mean()),
        interval=interval(successes[which].mean(1)),
        all_positions=int(exact.sum()),
        both=int(both.sum()),
        neither=int(((1 - y[:, 0]) * (1 - y[:, 1])).sum()),
        different_regions=changes,
        erased=int(no.sum()),
        intact_only=int((y > no).sum()),
        erased_only=int((y < no).sum()),
        question_effect=float(diff.mean()),
        effect_interval=interval(diff[which].mean(1)),
        failed=sum(bool(x["failed"]) for x in direct),
        reading_seconds=sum(costs) / 1e9,
        median_ms=median(costs) / 1e6 if costs else None,
        two_questions_per_page_seconds=(sum(costs) + camera) / 1e9,
    )
    return result, y, diff


def panel(docs, view, seed, reps):
    d = {}
    y = {}
    series = {}
    sample = draws(len(docs), seed, reps)
    for k in emit.ARMS:
        d[k], y[k], effect = measure(docs, view, k, sample)
        series[k] = y[k].mean(1)[sample].mean(1)
        series[k + "-erased"] = effect[sample].mean(1)
    changes = {}
    for one, two in CONTRASTS:
        diff = y[one] - y[two]
        changes[one + "-" + two] = dict(
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            delta=float(diff.mean()),
            interval=interval(series[one] - series[two]),
        )
    return dict(pairs=len(docs), arms=d, contrasts=changes), series


def summary(records, qualified, reps=DRAWS):
    output = {}
    cameras = {}
    rates = {}
    for view in emit.VIEWS:
        groups = {}
        samples = []
        for i, key in enumerate(sources.COLLECTIONS):
            docs = [x for x in records if x["key"] == key]
            groups[key], series = panel(docs, view, SEED + i, reps)
            samples.append(series)
            cameras[key] = dict(
                cells=sum(x["printed"] for x in docs),
                recovered=sum(x["detected"] for x in docs),
                unassigned=sum(x["unassigned"] for x in docs),
                total_seconds=sum(x["camera_ns"] for x in docs) / 1e9,
                median_ms=median(x["camera_ns"] for x in docs) / 1e6,
            )
        average = {k: np.mean([d[k] for d in samples], axis=0) for k in samples[0]}
        perf = {
            k: float(np.mean([d["arms"][k]["fraction"] for d in groups.values()])) for k in emit.ARMS
        }
        contrasts = {
            a + "-" + b: dict(delta=perf[a] - perf[b], interval=interval(average[a] - average[b]))
            for a, b in CONTRASTS
        }
        effect = np.mean([g["arms"]["predict"]["question_effect"] for g in groups.values()])
        contrasts["predict-erased"] = dict(
            delta=float(effect), interval=interval(average["predict-erased"])
        )
        gain = {
            key: contrasts[key]["interval"][0] > 0
            for key in ("predict-direct", "predict-displaced", "predict-erased")
        }
        gains_by_language = {
            k: float(
                np.mean(
                    [
                        d["contrasts"]["predict-direct"]["delta"]
                        for name, d in groups.items()
                        if name.startswith(k)
                    ]
                )
            )
            for k in ("en", "zh")
        }
        gain["retain"] = min(gains_by_language.values()) >= -0.03 - 1e-12
        output[view] = dict(
            groups=groups,
            macro=perf,
            contrasts=contrasts,
            criteria=gain,
            difference_by_language=gains_by_language,
            transfer=qualified and all(gain.values()),
        )
        rates[view] = {
            k: np.array(
                [
                    r["exact"]
                    for d in records
                    for r in d["rows"]
                    if r["model"] == k and r["question"] == "aligned" and r["view"] == view
                ]
            )
            for k in emit.ARMS
        }
    cross = {
        k: dict(
            only_glyph=int((rates["glyph"][k] & ~rates["image"][k]).sum()),
            only_image=int((rates["image"][k] & ~rates["glyph"][k]).sum()),
            both=int((rates["glyph"][k] & rates["image"][k]).sum()),
        )
        for k in emit.ARMS
    }
    return dict(views=output, transitions=cross, camera=cameras)


def main(pin, proof):
    t = perf_counter()
    c = cpu()
    if not __debug__ or OUTPUT.exists() or PRIVATE.exists():
        raise FileExistsError(OUTPUT)
    spec, seen = verify.verified(pin, proof)
    source = sources.inputs(emit.COHORT)
    file = read(sources.OUT)
    assert sha(sources.Y) == file["targets"] and len(seen) == spec["pages"] == file["pairs"]
    targets = read(sources.Y)
    rows = [join(v, y, x) for v, y, x in zip(seen, targets, source, strict=True)]
    result = summary(rows, file["qualified"])
    h = save_rows(PRIVATE, rows)
    assert list(load_rows(PRIVATE, h)) == rows and sha(verify.OUT) == proof and sha(emit.OUT) == pin
    write(
        OUTPUT,
        dict(
            **result,
            source=emit.COHORT,
            answers=pin,
            geometry=proof,
            grades=h,
            draws=DRAWS,
            code=sha("research/answer_transfer/grade.py"),
            seed=SEED,
            cost=receipt(c, t),
        ),
    )
    print({k: v["transfer"] for k, v in result["views"].items()}, sha(OUTPUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
