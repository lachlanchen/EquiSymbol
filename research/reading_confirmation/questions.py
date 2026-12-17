"""Recover physical evidence on two independent layouts after both prediction seals."""

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import json
import sys
from time import perf_counter
from zipfile import ZipFile

from radial.ilm.paper import BookInput
from research.visual_reading import replay
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from . import emit, generator, requests as q, reserve as r, analysis

OUT = r.PUBLIC / "result.json"
LEDGER = r.PRIVATE / "grades.gz"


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
        for meta in emit.work(docs, photos, model):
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


def score_article(record, targets, pictures, answers, calls, fonts, get):
    assert record["id"] == pictures["id"] == targets["id"]
    k = record["key"]
    assert targets["key"] == k
    passage = record["passage"]
    texts = [BookInput("trained").stream(t).blind().visual for t in record["questions"]]
    sizes = [len(x) for x in texts]
    truth = targets["targets"]
    assert len(truth) == 2
    scores = defaultdict(list)
    scans = {}
    for view in r.VIEWS:
        page, layout = fonts[k[:2], view].print(passage)
        assert list(page.size) == pictures["sizes"][view]
        png = get("pages", pictures[view])
        assert png == r.old.encode(page, "clean")
        visible = {i for i, p in enumerate(layout) if p.visible}
        groups = {}
        for x in calls:
            if x["format"] != view:
                continue
            out = x["reply"]
            h = out.get("scan")
            arm = x["camera"]
            if arm not in groups:
                scan = json.loads(get("crops", h)) if h else None
                inputs = replay.inspect_route(png, None, layout, sizes, truth, scan)
                groups[arm] = (h, inputs)
                scans[arm + "-" + view] = dict(cells=len(layout), ink=len(visible), cuts=len(inputs[1]))
            ref, inputs = groups[arm]
            j = x["slot"]

            def evaluate(y):
                assert y.get("scan") == ref
                return replay.local_score(
                    y, inputs, True, texts[j], j, passage, truth[j], visible, lambda h: get("answers", h)
                )

            hit = evaluate(out)
            times = []
            for t in x["timing"]:
                m = hit if t["verified"] else evaluate(t["difference"])
                times.append(
                    dict(
                        sweep=t["sweep"],
                        identical=t["verified"],
                        **replay.price(t),
                        **{name: m[name] for name in ("exact", "spelling", "both_criteria")},
                    )
                )
            label = replay.native(arm, view, x["condition"])
            assert len(scores[label]) == j
            scores[label].append(dict(**hit, timing=times))
    scores.update(replay.other_scores(answers, passage, truth))
    assert all(len(ss) == 2 for ss in scores.values())
    return dict(key=k, id=record["id"], scores=scores, scans=scans)


def recount(pin, gen):
    a, b, docs, photos, answers, outcomes = validate(pin, gen)
    assert sha(r.Y) == read(r.OUT)["targets"]
    labels = {x["id"]: x for x in read(r.Y)}
    assert len(labels) == read(r.OUT)["passages"]
    fonts = {(k, v): r.printer(k, v) for k in r.FONTS for v in r.VIEWS}
    rows = []
    with ExitStack() as stack:
        archives = {
            k: stack.enter_context(ZipFile(emit.FOLDER / (k + ".zip")))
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
                score_article(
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


def main(pin, gen):
    t = perf_counter()
    c = cpu()
    if not __debug__ or OUT.exists() or LEDGER.exists():
        raise ValueError("Require fresh grading")
    code = {
        str(Path(f).resolve().relative_to(Path.cwd())): sha(f)
        for f in [
            __file__,
            analysis.__file__,
            replay.__file__,
            replay.verify.__file__,
            replay.original.__file__,
            generator.__file__,
            emit.__file__,
        ]
    }
    a, b, records = recount(pin, gen)
    systems = tuple(a["models"])
    summary = analysis.summarize(records, systems)
    times = analysis.cost_per_hit(records, systems)
    decision = analysis.decision(systems, summary, a, b, times)
    h = save_rows(LEDGER, records)
    assert list(load_rows(LEDGER, h)) == records
    write(
        OUT,
        dict(
            inputs=[pin, gen],
            code=code,
            ledger=h,
            articles=len(records),
            stats=summary,
            timing=times,
            decision=decision,
            cost=receipt(c, t),
        ),
    )
    print("verified", len(records), sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
