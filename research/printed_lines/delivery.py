"""Compare both in-memory and rehydrated records, including every pixel and mark."""

from pathlib import Path
from time import perf_counter
import gc
import json
import subprocess
import sys
import tempfile
import torch
from research.scientific_reading import papers, study as sc
from research.paper_on_desk import study as ps, inputs
from equisymbol import paper_search as app, long_paper
from . import study as s, sources
from .study import c

RULE = "5ef2bfd0c8351dbba5aefe3f2f2fb892b83c287003fec49bfb9c745f48edf889"
QUESTION = "0f9a6d83a12596563a9dc2ef644ec876f1b3137891d4c9c89e88084310586e5a"


def release():
    return [
        *sources.sources(),
        s.R / "delivery.py",
        "equisymbol/paper_search.py",
        "equisymbol/long_paper.py",
        "tools/ilm-search",
        c.check(s.W / "lines.safetensors", app.LINE),
        c.check(s.A / "whole.md", RULE),
        c.check(s.path("questions"), QUESTION),
    ]


def canonical(record):
    return json.dumps(
        record,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def exercises(bindings):
    trial = ps.read("reserve", inputs.RESERVE)["cases"][:4]
    docs = papers.original("train")[1]
    for e in trial:
        assert e["split"] == "train"
        file = ps.W / (e["arxiv"] + ".pdf")
        rec = ps.W / ("call-%02d.json" % e["ordinal"])
        v = c.read(rec)
        assert v["id"] == e["id"] and v["outcome"] == 200 and file.name == v["file"]
        bindings.update(c.pins([file, rec]))
        items = docs[e["arxiv"]]["qas"]
        assert [c.digest(q["question_id"]) for q in items] == e["questions"]
        yield file, [q["question"] for q in items]


def fixed(env):
    assert env.record["hashes"] == {n: c.digest(data) for n, data in env.files.items()}
    assert len(env.record["hits"]) == 5
    return c.digest(canonical(env.record))


def parity(engine, file, prompts):
    raw = file.read_bytes()
    tic = perf_counter()
    box = engine.open(raw)
    indexed = perf_counter() - tic
    ref = []
    channels = []
    for k, q in enumerate(prompts):
        answer = box.ask(q)
        ref.append(fixed(answer))
        if k == 0:
            for name, value in (
                ("EQG", answer.files["question.eqg"]),
                (
                    "IDs",
                    answer.record["question"]["symbols"]
                    if not answer.record["question"]["missing"]
                    else None,
                ),
            ):
                if value:
                    alt = box.ask(value)
                    assert alt.files == answer.files and fixed(alt) == ref[-1]
                    channels.append(name)
    assert not isinstance(box.paper, long_paper.LongPaper)
    meta = box.paper.meta
    del box
    start = perf_counter()
    lazy = app.Volume(long_paper.open_volume(engine.reader, raw, always=True))
    second = perf_counter() - start
    assert isinstance(lazy.paper, long_paper.LongPaper)
    assert lazy.paper.meta == meta
    for q, sig in zip(prompts, ref, strict=True):
        assert fixed(lazy.ask(q)) == sig
    return dict(
        paper=c.digest(raw),
        pages=meta["pages"],
        regions=meta["fields"],
        marks=meta["marks"],
        lost=meta["lost"],
        channels=channels,
        questions=len(ref),
        full=ref,
        eager_seconds=indexed,
        compact_seconds=second,
        seconds=perf_counter() - tic,
    )


def command(file, prompts, sample):
    with tempfile.TemporaryDirectory(dir=s.W) as base:
        dest = Path(base) / "out"
        then = perf_counter()
        p = subprocess.run(
            [
                sys.executable,
                "-m",
                "equisymbol.paper_search",
                str(file),
                *prompts,
                "--answer",
                "--out",
                str(dest),
            ],
            check=True,
            capture_output=True,
        )
        elapsed = perf_counter() - then
        assert len(p.stdout.splitlines()) == 1 + len(prompts)
        assert len(list(dest.iterdir())) == len(sample["full"])
        for i, sig in enumerate(sample["full"], 1):
            target = dest / ("q%03d" % i)
            doc = c.read(target / "reading.json")
            assert c.digest(canonical(doc)) == sig
            assert {
                p.name: c.sha(p) for p in target.iterdir() if p.name != "reading.json"
            } == doc["hashes"]
        return dict(
            questions=len(prompts),
            stdout=c.digest(p.stdout),
            seconds=elapsed,
            stderr=c.digest(p.stderr),
        )


def main(pin):
    t, b = s.begin(
        "delivery",
        *release(),
        c.check(sc.ARCHIVE, sc.SOURCE),
        c.check(s.path("check"), pin),
    )
    s.read("check", pin)
    torch.set_num_threads(1)
    tic = perf_counter()
    engine = app.Engine.load()
    restore = perf_counter() - tic
    data = list(exercises(b))
    records = []
    for file, qs in data:
        records.append(parity(engine, file, qs))
        print(file.name, len(qs), records[-1]["seconds"], flush=True)
    del engine
    gc.collect()
    assert len(records) == 4 and sum(r["questions"] for r in records) == 15
    cli = command(*data[0], records[0])
    s.finish("delivery", t, b, restore=restore, documents=records, cli=cli)


if __name__ == "__main__":
    main(sys.argv[1])
