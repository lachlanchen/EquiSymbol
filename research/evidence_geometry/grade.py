"""Reconstruct every marked region, including all errors, only after generation."""

from __future__ import annotations
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

from research.visual_reading import replay
from research.stream_legend import read, sha
from research.stream_exam_kit import load_rows
from research.context_words import reserve as earlier
from research.reading_confirmation import questions as judge, analysis as original
from research.context_words.confirmation import generator as previous
from research.question_change import paths as d
from . import emit, analysis, generator, reserve as current


def code():
    names = [
        __file__,
        emit.__file__,
        analysis.__file__,
        judge.__file__,
        original.__file__,
        replay.__file__,
        replay.verify.__file__,
        replay.original.__file__,
        generator.__file__,
        generator.primary.__file__,
        previous.__file__,
    ]
    return {str(Path(f).resolve().relative_to(Path.cwd())): sha(f) for f in names}


def control(docs):
    """Earlier published complete visual generator outputs, used only on the old prints."""
    ticket = emit.history()
    x = d.read(previous.OUT, ticket["inputs"][1])
    assert x["bindings"]["plan"] == emit.STUDY
    rows = list(load_rows(previous.PATH, x["answers"]))
    clock = list(load_rows(previous.CLOCK, x["timings"]))
    assert len(rows) == len(docs) * 6 and len(clock) == emit.q.expected(docs)
    for sample, meta in zip(rows, load_rows(emit.dev.BODIES, read(emit.dev.OUT)["bodies"]), strict=True):
        assert all(sample[k] == v for k, v in meta.items())
    for row, (s, i) in zip(clock, emit.q.sweeps(rows), strict=True):
        assert row["sweep"] == s and row["index"] == i and row["ns"] > 0
    return x, rows, clock


def validate(stage, pin, gen):
    a = emit.closed(stage, pin)
    _, folder = emit.paths(stage)
    plan = a["bindings"]["plan"]
    fresh = stage == "fresh"
    q = emit.q if fresh else emit.dev
    _, docs = q.inputs(plan)
    photos = read(q.LEDGER)
    if fresh:
        b, samples, clock = generator.check(gen)
        assert b["bindings"]["deployment"] == pin
    else:
        assert gen is None and plan == emit.STUDY
        b, samples, clock = control(docs)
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


def recount(stage, pin, gen):
    a, b, docs, photos, answers, outcomes = validate(stage, pin, gen)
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
    return a, b, rows


def merge(rows):
    """Use the earlier Bound reading unchanged, recording the generator identity check."""
    ticket = emit.history()
    old = load_rows(emit.baseline.LEDGER, ticket["ledger"])
    assert len(rows) == ticket["articles"] == 385
    for new, item in zip(rows, old, strict=True):
        assert (new["id"], new["key"]) == (item["id"], item["key"])
        for name, data in item["scores"].items():
            if name.startswith("qwen-"):
                assert new["scores"][name] == data
            if name.startswith("bound-"):
                assert name not in new["scores"]
                new["scores"][name] = data
        for v in current.VIEWS:
            k = "bound-" + v
            new["scans"][k] = item["scans"][k]
            assert new["scans"][k] == new["scans"]["deep-" + v]
    return ticket
