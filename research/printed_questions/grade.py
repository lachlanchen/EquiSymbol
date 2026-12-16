"""Compare a stopped string with an exact quotation, keeping the difference visible."""

from collections import Counter
from itertools import product
import sys
from time import perf_counter

import numpy as np

from research.answer_transfer import grade as original, sources
from research.pooled_reader import transfer as native, transfer_grade as paper, transfer_time as watch
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from . import emit
from .prepare import VIEWS, PUBLIC, PRIVATE

OUT = PUBLIC / "result.json"
LEDGER = PRIVATE / "measures.jsonl.gz"
SYSTEMS = (*native.NAMES, "predict", "anchor", "pages", *VIEWS, "unique")
CONTRASTS = (
    ("aligned", "image"),
    ("aligned", "unique"),
    ("image", "question"),
    ("image", "text"),
    ("pages", "image"),
    ("predict", "image"),
    ("anchor", "image"),
    ("fixed", "image"),
    ("blocked", "image"),
    ("offset", "image"),
)
CODE = (
    *paper.CODE,
    "research/printed_questions/grade.py",
    "research/pooled_reader/transfer_time.py",
    "research/visual_anchors/time.py",
)


def visible(text):
    return "".join(text.split())


def matches(text, needle):
    if not needle:
        return 0
    count = 0
    k = text.find(needle)
    while k >= 0:
        count += 1
        k = text.find(needle, k + 1)
    return count


def check_span(response, source, intervals):
    forms = {source[a:b] for a, b in intervals}
    rendered = {visible(form) for form in forms}
    assert rendered and "" not in rendered
    output = response["text"]
    proposed = visible(output)
    occurrence = matches(visible(source), proposed)
    stopped = response["stop"] == "eos"
    hit = stopped and proposed in rendered
    return dict(
        eos=stopped,
        strict=stopped and output in forms,
        exact=hit,
        unique=hit and occurrence == 1,
        coincident=hit and occurrence > 1,
        empty=not proposed,
        unsupported=bool(proposed) and occurrence == 0,
        on_page=occurrence > 0,
    )


def join(page, targets, reader, responses):
    key = page["key"]
    article = page["id"]
    source = page["passage"]
    assert all(x["key"] == key and x["id"] == article for x in (targets, reader, *responses))
    assert [(r["slot"], r["view"]) for r in responses] == list(product(range(2), VIEWS))
    truth = targets["targets"]
    seen = set(i for i, c in enumerate(source) if not c.isspace())
    assert len(truth) == 2
    props = reader["image"]
    observations = {}
    auxiliary = {}
    for name in SYSTEMS:
        if name in VIEWS:
            measures = [check_span(r, source, truth[r["slot"]]) for r in responses if r["view"] == name]
            auxiliary[name] = measures
            observations[name] = [p["exact"] for p in measures]
        elif name == "unique":
            observations[name] = [p["unique"] for p in auxiliary["image"]]
        else:
            probes = []
            for i, out in enumerate(props[name]):
                assert out["slot"] == i
                hit, strict = original.score(out | {"view": "image"}, truth[i], seen)
                assert hit == out["exact"] and strict == out["strict"]
                probes.append(hit)
            observations[name] = probes
    assert all(len(pair) == 2 for pair in observations.values())
    return dict(
        key=key,
        id=article,
        truth=observations,
        generator=auxiliary,
        timed=[r["clock"] for r in responses if r["view"] == "image"],
    )


def average(groups, reps=10000):
    estimates = {}
    distributions = []
    values = []
    for i, k in enumerate(sources.COLLECTIONS):
        rows = [r for r in groups if r["key"] == k]
        assert len(rows) == 64 and all(r["timed"] == [j < 8] * 2 for j, r in enumerate(rows))
        scores = {}
        y = {}
        samples = {}
        pick = original.draws(len(rows), original.SEED + i, reps)
        for name in SYSTEMS:
            x = np.array([r["truth"][name] for r in rows], dtype=np.int8)
            y[name] = x
            curve = x.mean(1)[pick].mean(1)
            samples[name] = curve
            m = dict(
                n=int(x.size),
                exact=int(x.sum()),
                fraction=float(x.mean()),
                interval=original.interval(curve),
                both=int(x.prod(1).sum()),
                neither=int((1 - x).prod(1).sum()),
                one=int((x.sum(1) == 1).sum()),
                timed_correct=int(x[:8].sum()),
            )
            if name in VIEWS:
                rates = Counter()
                for row in rows:
                    for item in row["generator"][name]:
                        rates.update({g: int(value) for g, value in item.items()})
                assert m["exact"] == rates["exact"] == rates["unique"] + rates["coincident"]
                assert rates["empty"] + rates["unsupported"] + rates["on_page"] == x.size
                m["counts"] = dict(rates)
            scores[name] = m
        effects = {}
        for a, b in CONTRASTS:
            diff = y[a] - y[b]
            effects[a + "-" + b] = dict(
                wins=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                delta=float(diff.mean()),
                interval=original.interval(samples[a] - samples[b]),
            )
        estimates[k] = dict(scores=scores, effects=effects)
        distributions.append(samples)
        values.append(y)
    means = {k: float(np.mean([v[k] for v in values])) for k in SYSTEMS}
    curves = {k: np.mean([d[k] for d in distributions], axis=0) for k in SYSTEMS}
    effects = {
        a + "-" + b: dict(delta=means[a] - means[b], interval=original.interval(curves[a] - curves[b]))
        for a, b in CONTRASTS
    }
    evidence = effects["image-question"]["interval"][0] > 0
    panels = {
        g: row["effects"]["aligned-image"]["interval"][0] >= -0.03 - 1e-12
        for g, row in estimates.items()
    }
    return dict(
        collections=estimates,
        average=means,
        effects=effects,
        limits=panels,
        comparator=evidence,
        quality=bool(evidence and all(panels.values())),
    )


def price(result, gen, native_cost, answers, timing):
    def uuid(rec):
        assert all("boards" in x and len(x["boards"]) == 1 for x in rec)
        unique = {b["boards"][0]["uuid"] for b in rec}
        assert len(unique) == 1
        return unique.pop()

    gid = uuid(gen["energy"])
    assert gid == uuid(native_cost["board"])
    units = gen["parameters"]["learned"], native_cost["load"]["linked"]["learned"]
    assert units == (2127532032, 401421)
    q = gen["measures"]
    native_time = native_cost["seconds_and_latency"]["linked"]
    assert q["calls"] == native_time["calls"] == 192
    assert q == emit.latency(timing, answers)
    hits = {
        k: sum(x["scores"][k]["timed_correct"] for x in result["collections"].values())
        for k in ("aligned", "image")
    }
    seconds = {k: clock["total_seconds"] for k, clock in (("aligned", native_time), ("image", q))}
    time_each = {k: seconds[k] / (3 * n) if n else None for k, n in hits.items()}

    def ratio(times):
        return times["image"] / times["aligned"] if all(times.values()) else None

    duration = ratio(seconds)
    parity = q["calls"] == q["verified"]
    passed = result["quality"] and parity
    return dict(
        physical_board=gid,
        learned=dict(image=units[0], aligned=units[1]),
        parameters_ratio=units[0] / units[1],
        peak_gpu_bytes=dict(
            image=gen["cost"]["allocated"], aligned_with_controls=native_cost["cost"]["allocated"]
        ),
        load_seconds=dict(image=gen["load"], aligned=native_cost["load"]["linked"]["load_seconds"]),
        queries=64,
        calls=192,
        hits=hits,
        seconds=seconds,
        latency=dict(image=q, aligned=native_time),
        seconds_per_correct=time_each,
        ratio_time_per_correct=ratio(time_each) if parity else None,
        speed_ratio=duration,
        verified=parity,
        parameters_at_quality=passed and units[0] >= 100 * units[1],
        speed_at_quality=passed and duration >= 100,
    )


def main(generator, pooled, clock):
    begin = perf_counter()
    root = emit.prep.cpu()
    if OUT.exists() or LEDGER.exists() or not __debug__:
        raise FileExistsError(OUT)
    if sha(paper.OUT) != pooled or sha(watch.OUT) != clock:
        raise ValueError("Require all external results")
    code = {k: sha(k) for k in CODE}
    release, outputs, timing = emit.check(generator)
    doc = read(paper.OUT)
    assert doc["code"] == {k: sha(k) for k in paper.CODE}
    assert sha(native.FREEZE) == doc["answers"]
    assert read(native.FREEZE)["bindings"]["earlier"]["earlier"] == release["bindings"]["earlier"]
    cost = read(watch.OUT)
    assert cost["quality"] == pooled and cost["ledger"] == sha(watch.TIMES)
    assert cost["source"] == {k: sha(k) for k in watch.CODE}
    pool = list(load_rows(paper.LEDGER, doc["ledger"]))
    assert sha(sources.Y) == read(sources.OUT)["targets"]
    sources_x = sources.inputs(emit.prep.large.COHORT)
    truth = read(sources.Y)
    groups = [
        join(page, target, rec, outputs[6 * i : 6 * i + 6])
        for i, (page, target, rec) in enumerate(zip(sources_x, truth, pool, strict=True))
    ]
    assert len(groups) * 6 == len(outputs) == 1536
    stats = average(groups)
    for k, v in stats["collections"].items():
        for name in SYSTEMS:
            if name in VIEWS or name == "unique":
                continue
            expected = doc["image"]["collections"][k]["arms"][name]
            assert all(v["scores"][name][a] == expected[a] for a in ("n", "exact", "interval", "both"))
    charges = price(stats, release, cost, outputs, timing)
    h = save_rows(LEDGER, groups)
    assert list(load_rows(LEDGER, h)) == groups and code == {k: sha(k) for k in CODE}
    write(
        OUT,
        dict(
            **stats,
            price=charges,
            ledger=h,
            inputs=dict(generator=generator, pooled=pooled, clock=clock),
            seed=original.SEED,
            draws=10000,
            code=code,
            cost=emit.prep.receipt(root, begin),
        ),
    )
    print("comparison", stats["quality"], charges["speed_ratio"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
