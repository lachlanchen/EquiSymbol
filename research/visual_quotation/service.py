"""Benchmark the complete independent reader and compare fresh CLI returns to sealed pixels."""

import os
from pathlib import Path
import json
import sys
from time import perf_counter_ns
import subprocess
import cv2
import numpy as np
import torch
from radial.ilm.tokens import vocabulary
from radial.stream_folio import png
from equisymbol import quote_visually as public
from equisymbol.visual_dialogue import ink, layout, volume, reading, atlas_book
from . import study as s, emit, seal, panel
from .study import c

TRACE = s.W / "service.jsonl.gz"


def publish(meta):
    files = {
        k: v
        for k, v in zip(
            public.FILES,
            (meta["bindings"][str(emit.fit.OUT)], public.FIELD_READER, layout.CHECKSUM),
            strict=True,
        )
    }
    for file, reference in zip(
        public.FILES, (emit.fit.OUT, s.SELECTOR, layout.WEIGHT), strict=True
    ):
        source = c.check(reference, files[file])
        path = s.MODEL / file
        if not path.exists():
            os.link(source, path)
        c.check(path, files[file])
    book = s.MODEL / public.MANIFEST
    item = dict(
        weights=files, training=meta["bindings"][str(s.path("fit"))], selector=s.GLANCE
    )
    if not book.exists():
        c.save(book, item)
        book.chmod(0o644)
    assert c.read(book) == item
    return {str(s.MODEL / k): v for k, v in files.items()} | c.pins([book])


def match(answer, expected, record):
    complete = expected["stop"] == "complete"
    assert (answer.get("status") == "quoted") == complete and answer[
        "opening"
    ] == record["openings"]["interval"]
    assert answer["request"] == record["question"]
    assert answer["row_zero_based"] == expected.get("position")
    if complete:
        assert (
            answer["page"] == expected["page"]
            and answer["ink"] == expected["ink"]
            and answer["box"] == expected["box"]
        )
        assert answer["scores"] == expected["scores"]
        assert all(answer["files"][k] == v for k, v in expected["files"].items())
    else:
        assert "ink" not in answer and not set(answer["files"]) & {
            "answer.png",
            "answer.eqg",
        }


def time_model(model, book, plans, answers):
    all_times = []
    for cohort, requests in plans.items():
        for i, r in enumerate(requests):
            for j, q in enumerate(r["questions"]):
                for view in emit.old.PRESENTATIONS:
                    fixed = answers[cohort, r["rank"], j, view]
                    goal = fixed["arms"]["interval"]
                    image = panel.pictured(q, view)
                    start = perf_counter_ns()
                    item = model.answer(book, image)
                    select = perf_counter_ns()
                    files = {k: c.digest(v) for k, v in item.assets().items()}
                    end = perf_counter_ns()
                    assert item.decision.address == goal.get("position") and list(
                        item.decision.scores
                    ) == goal.get("scores", [])
                    assert item.opening.title == fixed["openings"]["interval"]["title"]
                    assert files == goal.get("files", {}) and (
                        item.status == "quoted"
                    ) == (goal["stop"] == "complete")
                    all_times.append(
                        dict(
                            cohort=cohort,
                            i=i,
                            pool=r["pool"],
                            j=j,
                            view=view,
                            select_ns=select - start,
                            encode_ns=end - select,
                            time_ns=end - start,
                            status=item.status,
                            outputs=files,
                        )
                    )
        print("CPU", cohort, len(all_times), flush=True)
    return all_times


def profile(records):
    groups = {}
    for p in ("sign", "word", "all"):
        for v in ("typed", "picture", "all"):
            r = [z for z in records if z["pool"] in (p,) or p == "all"]
            r = [z for z in r if z["view"] == v or v == "all"]
            q = {
                k: np.percentile([z[k] * 1e-6 for z in r], [50, 95]).tolist()
                for k in ("select_ns", "encode_ns", "time_ns")
            }
            groups[p + "-" + v] = dict(
                n=len(r),
                quotes=sum(z["status"] == "quoted" for z in r),
                seconds=sum(z["time_ns"] for z in r) * 1e-9,
                median_p95_ms=q,
            )
    return groups


def inputs(d, r):
    d.mkdir(parents=True, exist_ok=True)
    q = r["questions"][0]
    pic = panel.pictured(q, "picture")
    (d / "image.png").write_bytes(png(pic))
    (d / "tokens.json").write_text(
        json.dumps(dict(vocabulary="native", ids=vocabulary().encode(q["text"])))
    )
    packet = reading.take(q["text"]).assets()["glyphs.eqg"]
    (d / "ask.eqg").write_bytes(packet)
    return [
        ("text", q["text"]),
        ("tokens", d / "tokens.json"),
        ("glyphs", d / "ask.eqg"),
        ("image", d / "image.png"),
        ("layout", d / "image" / "input"),
    ]


def fresh(plans, answers):
    checked = []
    for cohort, requests in plans.items():
        for pool in ("sign", "word"):
            r = next(x for x in requests if x["pool"] == pool)
            d = (
                s.W
                / "verification"
                / os.environ["INVOCATION_ID"]
                / (cohort + "-" + pool)
            )
            for kind, value in inputs(d, r):
                folder = d / kind
                view = "picture" if kind in ("image", "layout") else "typed"
                cmd = [
                    sys.executable,
                    "-m",
                    "equisymbol.quote_visually",
                    "--edition",
                    "fit",
                    "--" + kind,
                    str(value),
                    "--out",
                    str(folder),
                ]
                start = perf_counter_ns()
                # Private inputs, diagnostics and stdout are never part of the public receipt.
                with (d / (kind + ".log")).open("wb") as stream:
                    if subprocess.run(cmd, stdout=stream, stderr=stream).returncode:
                        raise ValueError((cohort, pool, kind))
                elapsed = perf_counter_ns() - start
                report = c.read(folder / "result.json")
                for k, v in report["files"].items():
                    c.check(folder / k, v)
                restored = reading.folder(folder / "input")
                source = answers[cohort, r["rank"], 0, view]
                assert ink.visual_hash(restored.picture()) == source["question"]
                match(report, source["arms"]["interval"], source)
                checked.append(
                    dict(
                        cohort=cohort,
                        pool=pool,
                        mode=kind,
                        ms=elapsed / 1e6,
                        status=report["status"],
                        output=c.sha(folder / "result.json"),
                        segments=len(restored.glyphs),
                    )
                )
    return checked


def run(key):
    t = s.start("service")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    meta, b = s.read("recount", key)
    info = c.read(s.path("emit"), b[str(s.path("emit"))])
    src = c.read(s.path("panel"), info["panel"])
    plans, _ = emit.access(src)
    published = publish(meta)
    extras = [
        c.M / "layout.py",
        c.M / "exchange.py",
        c.M / "atlas_book.py",
        "equisymbol/quote_visually.py",
        "equisymbol/located.py",
        "equisymbol/scan_vision.py",
        "radial/ilm/tokens.py",
        atlas_book.PUBLIC.relative_to(volume.BASE),
        "models/glyph-stream/bytes.json",
        *sorted(Path("models/glyph-stream/tiles").glob("*")),
    ]
    b |= published | s.bind(s.R / "service.py", *extras)
    answers = seal.pointers(list(c.consume(emit.OUTPUT, info["files"]["answers"])))
    before = perf_counter_ns()
    model = public.load(full=True)
    loaded = perf_counter_ns()
    with volume.library() as book:
        ready = perf_counter_ns()
        records = time_model(model, book, plans, answers)
    assert len(records) == 1024
    fresh_cases = fresh(plans, answers)
    extra = sum(
        p.numel() for p in layout.detector(path=s.MODEL / public.FILES[2]).parameters()
    )
    assert extra + model.dimensions()["parameters"] < 21_000_000
    sizes = {
        str(k): Path(k).stat().st_size
        for k in [*published, *extras, s.SHAPES, volume.CATALOGUE, volume.TILES]
    }
    s.end(
        "service",
        t,
        b,
        recount=key,
        sizes=sizes,
        warm=profile(records),
        fresh=fresh_cases,
        ledger=c.rows(TRACE, records),
        dimensions=model.dimensions(),
        page_detector_parameters=extra,
        load_ms=(loaded - before) / 1e6,
        open_ms=(ready - loaded) / 1e6,
    )
    print("All", len(records), len(fresh_cases), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
