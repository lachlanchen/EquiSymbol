"""Freeze a six-way study on the announced paper list, without reference access."""

from collections import Counter
from dataclasses import asdict
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import sys
import gc
import numpy as np
import torch
from radial.stream_folio import png
from equisymbol import (
    paper_interaction as link,
    printed_paper,
    article,
    paper_search as app,
    paper_reader as p,
    line_capture as lc,
)
from research.printed_lines import delivery
from research.paper_on_desk import inputs
from . import study as s, train
from .study import c

LOG = "queries.jsonl.gz"
PIXELS = "responses.zip"
HEAD = {
    "match": "match",
    "erase": "match",
    "plain": "link",
    "link": "link",
    "length": "match",
    "bm25": None,
}


def models(pin):
    record = s.read("train", pin)
    assert record["verified"] and record["training"] == train.PREPARE
    return s.file(record, train.WEIGHTS), record["files"][train.WEIGHTS]


def bindings(pin, downloads):
    return [
        *train.checks(),
        *delivery.release(),
        s.R / "emit.py",
        c.check(s.path("train"), pin),
        models(pin)[0],
        c.check(s.path("downloads"), downloads),
        inputs.prompt_file(),
    ]


def corpus(downloads):
    reserve = s.read("reserve", train.RESERVATION)
    doc = s.read("downloads", downloads)
    assert doc["bindings"][str(s.path("reserve"))] == train.RESERVATION
    prompts = {
        v["id"]: v["questions"] for v in c.consume(inputs.prompt_file(), inputs.PROMPTS)
    }
    assert len(prompts) == 281
    for j, row, call in zip(
        range(88, 144), reserve["cases"], doc["calls"], strict=True
    ):
        key = row["id"]
        assert key == call["id"] == c.digest(row["arxiv"]) and row["ordinal"] == j
        questions = prompts[key]
        assert all(set(q) == {"key", "at", "body"} for q in questions)
        assert [q["key"] for q in questions] == row["questions"]
        path = None
        if call["file"]:
            assert call["file"] == row["arxiv"] + ".pdf"
            path = s.file(doc, call["file"])
        yield row, path, questions


def process(engine, q, paper, fit, digest, add, t):
    out = dict(key=q["key"], error=None, arms={})
    start = perf_counter()
    try:
        field = engine.query(q["body"])
    except ValueError:
        out["error"] = "question"
        return out
    out["ink"] = article.visual.stamp(field.visual)
    t["question"] += perf_counter() - start
    start = perf_counter()
    features = paper.index.features(field)
    table = link.all_scores(engine.model, fit, paper.index, features)
    direct = np.any(features[0][:, list(link.DIRECT)] != 0, axis=1)
    out["direct"] = add(direct.astype("u1").tobytes(), True)
    assert np.all(table["link"][~direct] == 0)
    t["measure"] += perf_counter() - start
    rank = {}
    for k in link.ARMS:
        scores = table[k]
        order = paper.index.choose(scores, k=len(paper.addresses))
        assert len(order) == int(paper.index.index.valid.sum()) > 0
        result = printed_paper.Search(paper, field, order, k)
        tic = perf_counter()
        # One identical ordered list can serve more than one energy model.
        ids = tuple(x.location for x in order[:5])
        if ids in rank:
            known = rank[ids]
            pack = {
                **known,
                "hits": [
                    x | dict(score=h.score)
                    for x, h in zip(known["hits"], order[:5], strict=True)
                ],
            }
        else:
            packet = app.collect(result)
            for name, blob in packet.files.items():
                assert add(blob) == packet.record["hashes"][name]
            pack = packet.record
            rank[ids] = pack
        pack = pack | dict(
            method=k, model={"link": digest, "match": p.MATCH, None: None}[HEAD[k]]
        )
        t["ink/" + k] += perf_counter() - tic
        out["arms"][k] = dict(
            order=[asdict(x) for x in order],
            packet=pack,
            values=add(scores.astype("<f8").tobytes(), True),
        )
    return out


def observe(engine, fit, digest, add, t, row, path, questions):
    data = dict(id=row["id"], count=len(questions), regions=[], requests=[], error=None)
    if path is None:
        data["error"] = "missing-download"
        return data
    start = perf_counter()
    try:
        paper = app.Engine(engine).open(path).paper
    except ValueError as exc:
        data["error"] = "open/" + str(exc)
        return data
    torch.cuda.synchronize()
    end = perf_counter()
    t["index"] += end - start
    data.update(meta=paper.meta, index_s=end - start)
    for j, (address, r) in enumerate(
        zip(paper.addresses, paper.index.sources, strict=True)
    ):
        reg = dict(**asdict(address), error=paper.errors.get(j))
        if r is not None:
            assert r.cuts is not None
            reg.update(
                png=c.digest(png(r.original)),
                ink=article.visual.stamp(r.visual),
                marks=len(r.visual),
                cuts=add(r.cuts.tobytes(), True),
            )
        data["regions"].append(reg)
    t["evidence"] += perf_counter() - end
    data["requests"] = [
        process(engine, q, paper, fit, digest, add, t) for q in questions
    ]
    return data


def main(pin, downloads):
    t, b = s.begin("read", *bindings(pin, downloads), gpu=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = perf_counter()
    board = s.energy.energy()
    file, digest = models(pin)
    fit = link.restore(file, digest)
    cam = lc.Camera.load(app.ENGINE, app.LINE, "cuda:0")
    base = p.Reader.load(device="cuda:0", graphs=True)
    engine = printed_paper.Reader(base, cam)
    torch.cuda.synchronize()
    times = Counter(restore=perf_counter() - start)
    count = Counter()
    written = set()
    with TemporaryDirectory(dir=s.W) as root:
        dest = Path(root) / PIXELS
        with ZipFile(dest, "x", allowZip64=True) as archive:

            def add(blob, small=False):
                key = c.digest(blob)
                if key not in written:
                    archive.writestr(
                        key, blob, compress_type=ZIP_DEFLATED if small else ZIP_STORED
                    )
                    written.add(key)
                return key

            def assemble():
                for r, file, qs in corpus(downloads):
                    entry = observe(engine, fit, digest, add, times, r, file, qs)
                    count["papers"] += 1
                    count["questions"] += len(qs)
                    if entry["error"] is None:
                        count["opened"] += 1
                        for k in ("pages", "fields", "lost", "marks"):
                            count[k] += entry["meta"][k]
                        for ask in entry["requests"]:
                            for k, a in ask["arms"].items():
                                count["rank/" + k] += 1
                                count["answer/" + k] += a["packet"]["reply"] is not None
                    yield entry
                    gc.collect()
                    if count["papers"] % 4 == 0:
                        print(
                            count["papers"],
                            count["questions"],
                            round(perf_counter() - start, 2),
                            flush=True,
                        )
                    assert dest.stat().st_size < 4900 << 20

            log = c.rows(s.W / LOG, assemble())
        assert not (s.W / PIXELS).exists()
        dest.rename(s.W / PIXELS)
    assert count["papers"] == 56 and count["questions"] == 198
    s.finish(
        "read",
        t,
        b,
        board=board,
        files={LOG: log, PIXELS: c.sha(s.W / PIXELS)},
        blobs=len(written),
        fit=pin,
        weights=digest,
        downloads=downloads,
        counts=count,
        times=times,
        elapsed=perf_counter() - start,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
