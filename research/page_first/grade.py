"""Reconstruct every marked region, including all errors, only after generation."""

from __future__ import annotations
from collections import defaultdict
from contextlib import ExitStack
from zipfile import ZipFile

from research.visual_reading import replay
from research.stream_legend import read, sha
from research.stream_exam_kit import load_rows
from research.context_words import reserve as earlier
from research.reading_confirmation import questions as judge
from research.question_change import paths as d

from research.evidence_geometry import (
    grade as original_grade,
    generator,
    reserve as current,
    selection,
    analysis,
)
from . import emit, inputs as c

from itertools import product
from time import perf_counter
import sys
import numpy as np

from research.stream_exam_kit import save_rows
from research.glyph_law.inputs import bounds, receipt


closed = emit.closed


def history(stage, comparison):
    old = d.read(selection.DEV if stage == "development" else selection.RESULT, comparison)
    assert old["code"] == selection.code() and old["release"] == c.ORIGINAL
    if stage == "fresh":
        x = selection.verify(old["nomination"])
        assert x["short"] == "posterior"
    return old


def validate(stage, pin, comparison):
    a = closed(stage, pin)
    _, folder = emit.paths(stage)
    plan = a["bindings"]["plan"]
    old = history(stage, comparison)
    assert old["native"] == a["bindings"]["history"] and old["articles"] == (
        357 if stage == "fresh" else 385
    )
    gen = old["generator"]
    fresh = stage == "fresh"
    q = emit.q if fresh else emit.dev
    _, docs = q.inputs(plan)
    photos = read(q.LEDGER)
    if fresh:
        b, samples, clock = generator.check(gen)
        assert b["bindings"]["deployment"] == old["native"]
    else:
        assert plan == original_grade.emit.STUDY
        b, samples, clock = original_grade.control(docs)
        assert gen == original_grade.emit.history()["inputs"][1]
    assert b["bindings"]["plan"] == plan
    systems = tuple(a["models"])
    answers = defaultdict(list)
    for row in samples:
        answers[row["id"]].append(row | dict(timing=[]))
    for rec in clock:
        x = samples[rec["index"]]
        y = answers[x["id"]][x["slot"] * 3 + q.FORMATS.index(x["format"])]
        assert y["format"] == x["format"] and y["slot"] == x["slot"]
        y["timing"].append(rec)
    outcomes = defaultdict(list)

    def rows(k):
        p = k + ".gz"
        return iter(load_rows(folder / p, a["files"][p]))

    calls, times = rows("calls"), rows("clock")
    for model in systems:
        assert a["models"][model]["register"] == replay.hash_cells(replay.stamps())
        block = []
        for meta in emit.work(docs, photos, model):
            actual = next(calls)
            assert actual == meta | replay.price(actual) | dict(reply=actual["reply"])
            actual["timing"] = []
            outcomes[meta["id"]].append(actual)
            block.append(actual)
        assert len(block) == a["models"][model]["calls"] == 8 * len(docs)
        for sweep, index in emit.q.sweeps(block):
            row = next(times)
            assert (row["sweep"], row["index"], row["camera"]) == (sweep, index, model)
            replay.price(row)
            assert row["verified"] == (row["difference"] is None)
            block[index]["timing"].append(row)
        assert (
            sum(len(x["timing"]) for x in block) == a["models"][model]["timed"] == emit.q.expected(docs)
        )
    assert next(calls, None) is next(times, None) is None
    assert set(answers) == set(outcomes) == {x["id"] for x in docs}
    return a, b, docs, photos, answers, outcomes


def recount(stage, pin, comparison):
    a, b, docs, photos, answers, outcomes = validate(stage, pin, comparison)
    fresh = stage == "fresh"
    r = current if fresh else earlier
    plan = emit.q if fresh else emit.dev
    assert sha(r.OUT) == read(plan.OUT)["bindings"]["selection"] and sha(r.Y) == read(r.OUT)["targets"]
    labels = {x["id"]: x for x in read(r.Y)}
    assert len(labels) == read(r.OUT)["passages"]
    fonts = {
        (k, v): earlier.printer(("en" if k == "de" else k), v)
        for k in (("en", "zh", "de") if fresh else earlier.FONTS)
        for v in r.VIEWS
    }
    rows = []
    with ExitStack() as stack:
        archives = {
            k: stack.enter_context(ZipFile(emit.archive(stage, k)))
            for k in ["answers", "pages", "crops"]
        }
        seen = {k: set() for k in archives}

        def get(kind, key):
            data = replay.verify.verified_bytes(archives[kind], key)
            seen[kind].add(key)
            return data

        for i, (doc, photo) in enumerate(zip(docs, photos, strict=True), 1):
            identifier = doc["id"]
            rows.append(
                judge.score_article(
                    doc, labels[identifier], photo, answers[identifier], outcomes[identifier], fonts, get
                )
            )
            if i % 32 == 0:
                print("reconstructed", i, flush=True)
        assert all(
            len(seen[k]) == len(z.namelist()) and seen[k] == set(z.namelist())
            for k, z in archives.items()
        )
    old = history(stage, comparison)
    scores = load_rows(selection.ledger(stage), old["ledger"])
    for row, cached in zip(rows, scores, strict=True):
        assert row["id"] == cached["id"] and row["key"] == cached["key"]
        for k, v in cached["scores"].items():
            if k.startswith("qwen-"):
                assert row["scores"][k] == v
            if k.split("-", 1)[0] in ("bound", "posterior", "deep"):
                assert k not in row["scores"]
                row["scores"][k] = v
        for k, v in cached["scans"].items():
            arm, view = k.split("-", 1)
            if arm in ("bound", "posterior", "deep"):
                row["scans"][k] = v
                # All ordinary readers see exactly the same marks.
                assert row["scans"]["joint-" + view] == v
    return a, b, rows


r = current
rate = analysis.rate
observations = analysis.observations
REPEATS = analysis.REPEATS
SIZES = analysis.SIZES


def methods(fresh):
    assert fresh
    return c.ARMS + ("bound", "posterior")


def entry(row, names):
    """A contrast on two-question success cannot be inferred from the two marginals."""
    x = observations(row, names)
    for v in r.VIEWS:
        for a in names:
            for b in names:
                if a == b or not (b == "bound" or b in ("joint", "page", "predict")):
                    continue
                for metric, suffix in product(SIZES, ("", ":pair")):
                    k = "-" + v + ":" + metric + suffix
                    x["vs-" + b + "-" + a + k] = x[a + k] - x[b + k]
    return x


def estimate(records, names, *, fresh, repeats=REPEATS):
    seed = 617602
    rng = np.random.Generator(np.random.PCG64(seed))
    keys = r.NAMES if fresh else earlier.NAMES
    groups = {}
    collect = {}
    for index, k in enumerate(keys):
        items = [entry(x, names) for x in records if x["key"] == k]
        n = len(items)
        if not n:
            raise ValueError("Missing collection")
        if index == 0:
            fields = list(items[0])
        assert all(list(x) == fields for x in items)
        mat = np.array([list(x.values()) for x in items], dtype=np.float64)
        choices = rng.integers(n, size=(repeats, n))
        counts = np.zeros((repeats, n))
        np.add.at(counts, (np.arange(repeats)[:, None], choices), 1)
        assert np.all(counts.sum(1) == n)
        mu, draws = mat.mean(0), counts @ mat / n
        groups[k] = (mu, draws)
        collect[k] = dict(n=n, seed=seed, draw_order=index, rates=rate(fields, mu, draws))

    assert sum(x["n"] for x in collect.values()) == len(records)

    def macro(order):
        return rate(fields, *(np.mean([groups[k][i] for k in order], axis=0) for i in (0, 1)))

    pools = {"core": macro(r.CORE), "bilingual": macro(r.BILINGUAL)} if fresh else {"dev": macro(keys)}
    return dict(collections=collect, macro=pools, repeats=repeats)


def ledger(stage):
    return c.PRIVATE / (stage + "-scores.gz")


def output(stage):
    return c.PUBLIC / (stage + ".json")


def audit(stage, pin, other):
    model, generator, records = recount(stage, pin, other)
    y = history(stage, other)
    fresh = stage == "fresh"
    NAMES = methods(fresh)
    stats = estimate(records, NAMES, fresh=fresh)
    time = selection.pool(records, NAMES) if fresh else analysis.measure(records, NAMES)
    clock = time["bilingual"] if fresh else time
    ref = y["timing"]["bilingual"] if fresh else y["timing"]
    assert all(ref[k] == clock[k] for k in ref if k.split("-", 1)[0] in ("bound", "posterior", "qwen"))
    for key, group in stats["collections"].items():
        same = y["stats"]["collections"][key]
        assert group["n"] == same["n"]
        for k, value in group["rates"].items():
            if k in same["rates"]:
                assert abs(same["rates"][k]["value"] - value["value"]) < 1e-12
    h = save_rows(ledger(stage), records)
    assert records == list(load_rows(ledger(stage), h))
    return (
        dict(
            models=pin,
            prior=other,
            generator=y["generator"],
            articles=len(records),
            ledger=h,
            stats=stats,
            timing=time,
        ),
        model,
        generator,
    )


def code():
    return original_grade.code() | {
        str(c.ROOT / f): sha(c.ROOT / f) for f in ("grade.py", "emit.py", "release.py")
    }


def assess(stats, inventory):
    score = stats["macro"]["bilingual"]
    advantage = {v: score[f"vs-page-predict-{v}:exact:pair"] for v in r.VIEWS}
    gain = all(x["interval"][0] > 0 for x in advantage.values())
    checks = {}
    for name in c.ARMS:
        tests = {}
        for v in r.VIEWS:
            floor = analysis.retained(score, name, v)
            spelling = {
                k: stats["collections"][k]["rates"][f"vs-bound-{name}-{v}:spelling"]["value"]
                for k in r.BILINGUAL
            }
            size = inventory[name]["inventory"]["total"]
            tests[v] = dict(
                floor=floor,
                spelling=spelling,
                parameters=size,
                passed=floor["passed"]
                and min(spelling.values()) >= -0.03 - 1.0e-13
                and size <= 19_000_000,
            )
        checks[name] = dict(tests=tests, retained=all(q["passed"] for q in tests.values()))
    proposed = None
    if checks["predict"]["retained"] and (gain or not checks["page"]["retained"]):
        proposed = "predict"
    elif checks["page"]["retained"]:
        proposed = "page"
    return dict(
        contrasts=advantage, prediction_supported=gain, readers=checks, eligible_for_replay=proposed
    )


def main(fresh, prior_fresh):
    root = bounds(8, False)
    start = perf_counter()
    import cv2

    cv2.setNumThreads(1)
    file = c.PUBLIC / "decision.json"
    if not __debug__ or any(k.exists() for k in (ledger("fresh"), output("fresh"), file)):
        raise ValueError("Preserve existing scores")
    data, native, generator = audit("fresh", fresh, prior_fresh)
    old = emit.original.closed("fresh", native["bindings"]["history"])
    assert analysis.devices(old, generator) == analysis.devices(native, generator)
    story = dict(
        inputs=[fresh, prior_fresh],
        code=code(),
        release=native["bindings"]["models"],
        method=c.DESIGN,
        **assess(data["stats"], native["models"]),
    )
    d.save(output("fresh"), data)
    story["fresh"] = sha(output("fresh"))
    cost = receipt(root, start)
    assert cost["seconds"] < 7200 and not cost["swap_bytes"]
    d.save(file, story | dict(cost=cost))
    print("decision", story["eligible_for_replay"], sha(file), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
