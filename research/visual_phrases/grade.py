"""Recover physical evidence on two independent layouts after both prediction seals."""

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from research.visual_reading import replay
from research.stream_legend import read, write, sha
from research.emit_stream_inline import receipt
from research.stream_exam_kit import load_rows, save_rows
from research.context_words import requests as q, reserve as r
from research.reading_confirmation import questions as judge
from research.context_words.confirmation import emit as original, grade as prior, generator
from research.glyph_law.inputs import bounds
from . import emit, analysis, prepare as p

OUT = p.PUBLIC / "result.json"
LEDGER = p.PRIVATE / "grades.gz"


def validate(pin, gen):
    # Both complete archives and every planned request precede the target read.
    a = emit.closed(pin)
    b, samples, clock = generator.check(gen)
    plan = a["bindings"]["plan"]
    assert b["bindings"]["plan"] == plan
    assert b["bindings"]["deployment"] == a["bindings"]["decision"]
    _, docs = q.inputs(plan)
    photos = read(q.LEDGER)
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
        return iter(load_rows(emit.FOLDER / p, a["files"][p]))

    calls, times = rows("calls"), rows("clock")
    for model in systems:
        assert a["models"][model]["register"] == replay.hash_cells(replay.stamps())
        block = []
        for meta in original.work(docs, photos, model):
            actual = next(calls)
            assert actual == meta | replay.price(actual) | dict(reply=actual["reply"])
            actual["timing"] = []
            outcomes[meta["id"]].append(actual)
            block.append(actual)
        assert len(block) == a["models"][model]["calls"] == 8 * len(docs)
        for sweep, index in q.sweeps(block):
            row = next(times)
            assert (row["sweep"], row["index"], row["camera"]) == (sweep, index, model)
            replay.price(row)
            assert row["verified"] == (row["difference"] is None)
            block[index]["timing"].append(row)
        assert sum(len(x["timing"]) for x in block) == a["models"][model]["timed"] == 768
    assert next(calls, None) is next(times, None) is None
    assert set(answers) == set(outcomes) == {x["id"] for x in docs}
    return a, b, docs, photos, answers, outcomes


def recount(pin, gen):
    a, b, docs, photos, answers, outcomes = validate(pin, gen)
    assert sha(r.Y) == read(r.OUT)["targets"]
    labels = {x["id"]: x for x in read(r.Y)}
    assert len(labels) == read(r.OUT)["passages"]
    fonts = {(k, v): r.printer(k, v) for k in r.FONTS for v in r.VIEWS}
    rows = []
    with ExitStack() as stack:
        archives = {
            k: stack.enter_context(ZipFile(emit.PAGES if k == "pages" else emit.FOLDER / (k + ".zip")))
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


def merge(rows, earlier, old):
    if sha(prior.OUT) != earlier:
        raise ValueError("Require authenticated control grades")
    x = read(prior.OUT)
    if x["inputs"] != old:
        raise ValueError("Unmatched reading or generator")
    assert all(sha(k) == h for k, h in x["code"].items())
    baseline = list(load_rows(prior.LEDGER, x["ledger"]))
    assert len(rows) == len(baseline) == x["articles"] == 385
    for y, z in zip(rows, baseline, strict=True):
        assert (y["id"], y["key"]) == (z["id"], z["key"])
        for k, v in z["scores"].items():
            if k.startswith("qwen-"):
                assert y["scores"][k] == v
            elif k.startswith("interaction-"):
                assert k not in y["scores"]
                y["scores"][k] = v
        for layout in r.VIEWS:
            k = "interaction-" + layout
            assert k in y["scores"] and k + "-erased" in y["scores"]
            y["scans"][k] = z["scans"][k]
    return x


def main(pin, gen, earlier):
    t = perf_counter()
    c = bounds(10, False)
    import cv2

    cv2.setNumThreads(1)
    if not __debug__ or OUT.exists() or LEDGER.exists():
        raise ValueError("Require fresh grading")
    code = {
        str(Path(f).resolve().relative_to(Path.cwd())): sha(f)
        for f in [
            __file__,
            judge.__file__,
            analysis.__file__,
            replay.__file__,
            replay.verify.__file__,
            replay.original.__file__,
            generator.__file__,
            emit.__file__,
            prior.__file__,
            prior.analysis.__file__,
            original.__file__,
            prior.analysis.cost_per_hit.__code__.co_filename,
        ]
    }
    a, b, rows = recount(pin, gen)
    old = merge(rows, earlier, [a["bindings"]["reference"], gen])
    stats = analysis.summarize(rows)
    timing = analysis.cost_per_hit(rows, analysis.NAMES)
    for k, v in timing.items():
        if k.startswith(("qwen-", "interaction-")):
            assert v == old["timing"][k]
    decision = analysis.decision(stats, a, read(original.OUT), b, timing)
    digest = save_rows(LEDGER, rows)
    assert list(load_rows(LEDGER, digest)) == rows
    cost = receipt(c, t)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            inputs=[pin, gen, earlier],
            code=code,
            ledger=digest,
            articles=len(rows),
            stats=stats,
            timing=timing,
            decision=decision,
            cost=cost,
        ),
    )
    print("verified", len(rows), sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
