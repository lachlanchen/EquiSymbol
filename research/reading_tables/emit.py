"""Ask the application to answer each question directly. Close every arm before scoring."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path

from . import study as s, jobs
from .study import c

CODE = [
    "tools/ready_studio/runtime.py",
    "tools/ilm-first-pass",
    "tools/ilm-table-studio",
    "tools/read_glyphs.py",
    "research/train_stream_corpus.py",
    "research/one_field/metrics.py",
    "equisymbol/coherent_reading/reader.py",
    "equisymbol/studio_ink/quote.py",
    "equisymbol/studio_ink/strip.py",
    "equisymbol/studio_ink/desk.py",
    "equisymbol/studio_ink/typeset.py",
    "equisymbol/glyph_studio/profile.py",
    "equisymbol/letter_parts/port.py",
    "equisymbol/answer_runs/desk.py",
    "equisymbol/column_reading/scan.py",
    "equisymbol/paired_stream.py",
    "equisymbol/field_studio/workspace.py",
    "equisymbol/field_studio/__main__.py",
    "equisymbol/first_pass/studio.py",
    "equisymbol/first_pass/body.py",
    *[
        s.E / (file + ".py")
        for file in (
            "stream",
            "layout",
            "identity",
            "centres",
            "extent",
            "selector",
            "forms",
            "pattern",
            "desk",
            "cli",
        )
    ],
    s.R / "emit.py",
    s.R / "jobs.py",
    c.check(c.BASE / "first-pass/active.json", jobs.ACTIVE),
]

MODES = {"table": "table", "page": "rows", "quick": "quick-rows"}


def plan(arm, requests):
    for view in (
        ["picture", "typed", "uncorrected", "permuted"]
        if arm == "table"
        else ["picture", "typed"]
    ):
        for row in requests:
            grid = jobs.change(row["text"]) if view == "permuted" else row["text"]
            if view == "permuted" and row["collection"] != "hall":
                continue
            raster = view in ("picture", "uncorrected")
            val = s.W / (row["screen"] + ".png") if raster else grid
            yield row, view, "table-raw" if view == "uncorrected" else MODES[arm], val


def execute(arm, engine, requests, archive, *, short=False):
    import torch

    start = perf_counter()
    seen = set()
    records = []
    counts = {}
    views = {}

    def record(f):
        with ZipFile(f, "w", ZIP_DEFLATED, compresslevel=3) as z:
            for ordinal, (row, view, layout, value) in enumerate(plan(arm, requests)):
                detail = dict(
                    id=row["id"],
                    arm=arm,
                    view=view,
                    screen=row["screen"],
                    request=c.digest(row["request"]),
                    source=row["screen"]
                    if isinstance(value, Path)
                    else c.digest(value),
                    layout=layout,
                    streams={},
                    text={},
                )
                begin = perf_counter()
                try:
                    answer = engine.submit(
                        value, "answer", row["request"], layout=layout
                    )
                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    OSError,
                    OverflowError,
                    RecursionError,
                ) as exc:
                    detail.update(error=type(exc).__name__, message=str(exc)[:200])
                if arm == "page" and torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                elapsed = perf_counter() - begin
                detail["elapsed"] = elapsed
                if "error" not in detail:
                    detail["trace"] = answer.report
                    for part, item in (
                        ("input", answer.source),
                        ("question", answer.question),
                        ("answer", answer.reply),
                        ("citation", getattr(answer, "citation", None)),
                    ):
                        if item is None:
                            continue
                        raw = item.eqr
                        digest = c.digest(raw)
                        assert digest == item.record["eqr_sha256"]
                        detail["streams"][part] = digest
                        detail["text"][part] = item.text
                        if digest not in seen:
                            z.writestr(digest + ".eqr", raw)
                            seen.add(digest)
                counts.setdefault(view, Counter())["requests"] += 1
                col = counts[view]
                col["error"] += int("error" in detail)
                col["seconds"] += elapsed
                col["firsts"] += int(
                    detail.get("trace", {}).get("loading_seconds", 0) > 0
                    and arm != "table"
                )
                col["reused"] += int(detail.get("trace", {}).get("reused_image", False))
                records.append(detail)
                views.setdefault(view, []).append(elapsed)
                if len(records) % 48 == 0:
                    print(
                        arm,
                        view,
                        len(records),
                        round(perf_counter() - start, 2),
                        flush=True,
                    )
                if short and ordinal >= len(requests) * 2 - 1:
                    break

    key = c.install(archive, record)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(seen)
    import numpy as np

    for v, values in views.items():
        counts[v]["latency_p50_p95_s"] = np.percentile(values, [50, 95]).tolist()
    return key, records, counts, len(seen)


def main(arm, pin, model):
    assert arm in MODES
    t, b, roster = s.begin(arm, [*CODE, s.path("fit")], "jobs", pin)
    fit = s.read("fit", model)
    assert roster["lock"] == fit["bindings"][str(s.path("lock"))]
    assert model == c.sha(s.path("fit"))
    active = c.read(c.BASE / "first-pass/active.json", jobs.ACTIVE)
    c.verify(active["bindings"])
    from equisymbol.field_studio.__main__ import opened
    from equisymbol.first_pass.studio import factory as default
    from equisymbol.glyph_studio import profile

    # Set the same immutable byte and layout profile as the public command before
    # importing the table workspace, which also imports the general desk.
    profile.enable()
    from equisymbol.reading_tables.desk import factory as enhanced, FORMS, PROJECTION
    from research.train_stream_corpus import energy
    from research.one_field.metrics import energy as delta
    import torch

    torch.set_num_threads(1)
    tasks = s.lines("requests.jsonl.gz", roster)
    before = energy([0]) if arm == "page" else None
    archive = s.W / (arm + ".zip")
    if arm == "table":
        c.check(FORMS, PROJECTION)
    started = perf_counter()
    with opened(factory=enhanced if arm == "table" else default) as engine:
        if arm == "table":
            engine.version = fit["model"]
        digest, records, counts, number = execute(arm, engine, tasks, archive)
        if arm == "page":
            assert engine.ready.large
            torch.cuda.synchronize()
        else:
            assert not engine.ready.large
    runtime = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(0) if torch.cuda.is_initialized() else 0
    assert peak <= (19 << 30 if arm == "page" else 0)
    assert engine.ready.closed and engine.ready.app is None
    after = energy([0]) if arm == "page" else None
    board = delta(before, after) if after else None
    assert len(records) == (1344 if arm == "table" else 704)
    rows = arm + ".jsonl.gz"
    files = {archive.name: digest, rows: c.rows(s.W / rows, records)}
    print(arm, counts, flush=True)
    s.finish(
        arm,
        t,
        b,
        files,
        jobs=pin,
        fit=model,
        views=counts,
        total=len(records),
        unique_streams=number,
        peak=peak,
        before=before,
        after=after,
        board=board,
        elapsed=runtime,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
