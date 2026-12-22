"""Single-decision deployment and cover-to-cover packet and CLI checks on fixed subsets."""

from pathlib import Path
import os
import sys
import subprocess
from time import perf_counter as now
import numpy as np
from equisymbol import read_title as client
from equisymbol.visual_dialogue import (
    ink,
    volume,
    atlas_book,
    reading,
    unavailable_forms,
)
from radial.stream_folio import png
from . import study as s, emit
from .study import c
from .emit import forms

PUBLIC = s.A / "examples"
TRACE = s.W / "clocks.jsonl.gz"


def check(r, w, data):
    op = r["arms"]["replace"]
    received = op["answer"]
    assert r["question"] == w["request"]
    if op["guard"] is not None:
        status = op["guard"]["decision"]["strongest"]
        assert status == w["status"]
        assert w["options"] == op["guard"]
    else:
        status = op["status"]
        assert w["status"] == status
    assert op["opening"] == w["opening"]
    out = {k: v for k, v in w["files"].items() if k.startswith("answer.")}
    if status == "quoted":
        assert w["ink"] == received["ink"] and out == received["files"]
    else:
        assert not out
    assert data["method"] == "replace"
    if r["audit"] is None:
        assert data["evidence"] is None
    else:
        assert data["evidence"] == {
            k: v for k, v in r["audit"].items() if k not in ("labels", "roles")
        }
    return status


def roundtrip(r, reply, diagnostic):
    import json

    w, z = json.loads(json.dumps([reply.record, diagnostic], allow_nan=False))
    status = check(r, w, z)
    assert w["files"] == {k: c.digest(v) for k, v in reply.files.items()}
    return status


def calls(edition, sources, answers, book, trace):
    public = edition == "atlas"
    context = unavailable_forms.reference() if public else None
    start = now()
    net = client.load(
        client.source.load(names=book.entries if public else None, full=not public)
    )
    ready = now()
    det = client.source.layout.detector(
        path=client.source.ROOT / client.source.FILES[2]
    )
    process = now()
    times = []
    examples = {}
    for (src, img), r in zip(sources, answers, strict=True):
        assert src.items() <= r.items()
        if public:
            if r["entry"] >= 8:
                continue
            label = r["language"]
            kind = "atlas"
        else:
            code = (r["cohort"], r["pool"])
            group = examples.setdefault(code, set())
            if r["rank"] not in group and len(group) >= 8:
                continue
            group.add(r["rank"])
            label = r["language"]
            kind = "/".join(code)
        assert ink.visual_hash(img) == r["question"]
        body = png(img)
        a = now()
        channel = reading.take(body, detector=det)
        k = now()
        reply, marked, d = client.read(net, book, channel, inventory=context)
        stop = now()
        status = roundtrip(r, reply, d)
        assert ink.visual_hash(channel.picture()) == r["question"]
        sample = dict(
            question=r["question"],
            marked=c.digest(marked),
            call=kind,
            language=label,
            status=status,
            complete_ms=1e3 * (stop - a),
            layout_ms=1e3 * (k - a),
            read_ms=1e3 * (stop - k),
        )
        times.append(sample)
        trace.append(sample)
    assert len(times) == (96 if public else 128)
    return dict(
        records=len(times),
        reader_ms=(ready - start) * 1e3,
        detector_ms=(process - ready) * 1e3,
        median_p95_ms={
            k: np.percentile([r[k] for r in times], [50, 95]).tolist()
            for k in ("layout_ms", "read_ms", "complete_ms")
        },
    )


def outside(meta, b):
    # Preserve the first correct return and first failure per language without re-ranking.
    score = c.read(forms.file("source"), b[str(forms.file("source"))])
    from .result import OPEN

    queries = (
        x for x in c.consume(forms.REQUESTS, score["files"]["questions"]) if x["damage"]
    )
    record = {}
    rows = c.consume(emit.PUBLIC, meta["files"]["forms"])
    labels = c.consume(OPEN, meta["supplement"])
    for r, v, q in zip(rows, labels, queries, strict=True):
        assert emit.source.keys(r) == emit.source.keys(v) == emit.source.keys(q)
        g = v["arms"]["replace"]
        target = (
            "right"
            if g["correct"] and g["sent"]
            else "wrong"
            if not g["correct"]
            else "refused"
        )
        key = v["language"] + "-" + target
        if key in record:
            continue
        path = PUBLIC / key
        path.mkdir(parents=True, exist_ok=False)
        source = path / "input.png"
        source.write_bytes(png(emit.source.picture(q)))
        folder = path / "response"
        t = now()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "equisymbol.read_title",
                "--image",
                str(source),
                "--out",
                str(folder),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        elapsed = now() - t
        report = c.read(folder / "result.json")
        for f, h in report["files"].items():
            c.check(folder / f, h)
        address = c.read(folder / "title.json")
        status = check(r, report, address)
        assert ink.visual_hash(reading.folder(folder / "input").picture()) == q["image"]
        record[key] = dict(
            elapsed=elapsed,
            status=status,
            question=q["image"],
            query=q["query"],
            entry=q["entry"],
            slot=q["slot"],
            primary=g,
            baseline=v["arms"]["original"],
        )
    return record


def run(pin):
    t = s.begin("service")
    a, b = s.read("recount", pin)
    doc, _ = s.read("result", a["result"])
    h, _ = s.read("seal", doc["seal"])
    from equisymbol.binding_release import BINARY, FIT

    assert b[str(s.path("fit"))] == FIT
    c.check(s.OUT, BINARY)
    paths = [
        Path(z.removeprefix("/"))
        for z in Path("title-files.txt").read_text().splitlines()
    ]
    b |= s.bind(s.R / "service.py", *paths)
    rows = []
    with volume.library() as book:
        inside = calls(
            "book",
            emit.sources(b),
            c.consume(emit.ROWS, h["files"]["private"]),
            book,
            rows,
        )
    with atlas_book.open_book() as book:
        public = calls(
            "atlas",
            emit.census(b),
            c.consume(emit.PUBLIC, h["files"]["forms"]),
            book,
            rows,
        )
    examples = outside(dict(files=h["files"], supplement=doc["supplement"]), b)
    files = c.pins([p for p in sorted(PUBLIC.rglob("*")) if p.is_file()])
    s.end(
        "service",
        t,
        b,
        recount=pin,
        verified=len(rows),
        trace=c.rows(TRACE, rows),
        cli=examples,
        files=files,
        book=inside,
        atlas=public,
        project_bytes=sum(p.stat().st_size for p in paths),
        package=len(paths),
        invocation=os.environ["INVOCATION_ID"],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
