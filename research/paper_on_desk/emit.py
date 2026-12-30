"""Freeze application results for every reserved source before locating any reference."""

from collections import Counter
from dataclasses import asdict
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

import torch
from radial.stream_folio import png
from equisymbol import article, paper_reader as p, paper_packets as pk
from . import study as s, inputs, practice
from .study import c

NAME = "search.jsonl.gz"
BIN = "print.zip"
ARMS = ("match", "bm25")


def process(reader, raw, prompt, store, timer):
    try:
        stamp = perf_counter()
        field = reader.query(raw["body"])
    except ValueError:
        return dict(key=raw["key"], error="question")
    timer["question"] += perf_counter() - stamp
    item = dict(
        key=raw["key"], error=None, ink=article.visual.stamp(field.visual), arms={}
    )
    for arm in ARMS:
        stamp = perf_counter()
        search = prompt.rank(field, method=arm)
        timer["rank/" + arm] += perf_counter() - stamp
        stamp = perf_counter()
        envelope = pk.pack(search, answer=True)
        torch.cuda.synchronize()
        timer["reply_and_export/" + arm] += perf_counter() - stamp
        for name, blob in envelope.files.items():
            assert store(blob) == envelope.record["hashes"][name]
        item["arms"][arm] = dict(
            order=[asdict(x) for x in search.ranked], packet=envelope.record
        )
        index = prompt.index.index
        expected = {
            key for key, ok in zip(index.fields, index.valid, strict=True) if ok
        }
        assert len(search.ranked) == len(expected)
        assert {r.field for r in search.ranked} == expected
    return item


def observe(engine, row, path, questions, store, timer):
    data = dict(id=row["id"], error=None, count=len(questions), regions=[], requests=[])
    if path is None:
        data["error"] = "missing-download"
        return data
    start = perf_counter()
    try:
        book = engine.open(path)
    except ValueError as exc:
        data["error"] = "open/" + str(exc)
        return data
    torch.cuda.synchronize()
    end = perf_counter()
    timer["index"] += end - start
    data.update(meta=book.meta, index_s=end - start)
    for i, (address, r) in enumerate(
        zip(book.addresses, book.index.sources, strict=True)
    ):
        region = dict(**asdict(address), error=book.errors.get(i))
        if r is not None:
            assert r.cuts is not None
            region.update(
                png=c.digest(png(r.original)),
                marks=len(r.visual),
                ink=article.visual.stamp(r.visual),
                cuts=store(r.cuts.tobytes(), True),
            )
        data["regions"].append(region)
    timer["audit"] += perf_counter() - end
    data["requests"] = [process(engine, q, book, store, timer) for q in questions]
    return data


def main(downloads, practice_pin):
    t, b = s.begin(
        "read",
        *practice.sources(),
        s.R / "inputs.py",
        s.R / "emit.py",
        c.check(s.path("downloads"), downloads),
        c.check(s.path("practice"), practice_pin),
        c.check(s.path("reserve"), inputs.RESERVE),
        inputs.prompt_file(),
        gpu=True,
    )
    prior = s.read("practice", practice_pin)
    assert prior["requests"] == 15 and prior["read"] > 0
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    meter = s.energy.energy()
    tic = perf_counter()
    engine = p.Reader.load(device="cuda:0", graphs=True)
    torch.cuda.synchronize()
    timer = Counter(restore=perf_counter() - tic)
    counts = Counter()
    seen = set()
    with TemporaryDirectory(dir=s.W) as tmp:
        path = Path(tmp) / BIN
        with ZipFile(path, "x", allowZip64=True) as archive:

            def store(data, compress=False):
                k = c.digest(data)
                if k not in seen:
                    archive.writestr(
                        k, data, compress_type=ZIP_DEFLATED if compress else ZIP_STORED
                    )
                    seen.add(k)
                return k

            def flow():
                for row, path_in, questions in inputs.records(downloads):
                    data = observe(engine, row, path_in, questions, store, timer)
                    counts["papers"] += 1
                    counts["questions"] += len(questions)
                    if not data["error"]:
                        counts["paper_open"] += 1
                        for k in ("pages", "segments", "marks", "lost"):
                            counts[k] += data["meta"][k]
                        counts["seen"] += sum(not q["error"] for q in data["requests"])
                        for req in data["requests"]:
                            for a, r in req.get("arms", {}).items():
                                counts["reply/" + a] += int(bool(r["packet"]["reply"]))
                    print(
                        counts["papers"],
                        dict(counts),
                        round(perf_counter() - tic, 2),
                        flush=True,
                    )
                    yield data

            log = c.rows(s.W / NAME, flow())
        path.rename(s.W / BIN)
    assert counts["papers"] == 44 and counts["questions"] == 148
    files = {NAME: log, BIN: c.sha(s.W / BIN)}
    s.finish(
        "read",
        t,
        b,
        board=meter,
        files=files,
        recovery=dict(
            log_sha256="8b1022fc598379618696d5539d5bf20c156d34160be00e2b36e0f1229ee40e0b",
            completed_papers=0,
            previous_attempt="An assertion looked for validity flags on Document instead of Index on the first query. No paper rows were released. The check now compares distinct valid fields. Costs cover the completed invocation.",
        ),
        entries=len(seen),
        counts=dict(counts),
        durations=dict(timer),
        downloads=downloads,
        practice=practice_pin,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
