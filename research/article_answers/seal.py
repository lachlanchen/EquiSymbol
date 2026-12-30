"""Recover every compiled prefix and ink decision without consulting answer keys."""

from collections import Counter
from itertools import chain
from zipfile import ZipFile

import torch
from transformers import AutoProcessor
from radial import stream_visual_slots as release
from equisymbol.document_eye import conversation, excerpts
from . import sources as p, study as s, emit
from .study import c

ROWS = "responses.jsonl.gz"


def combine(source, parts):
    docs = []
    assert len(parts) == s.CHUNKS
    for i, pin in enumerate(parts):
        rec = s.read(emit.stage(i), pin)
        assert (
            rec["verified"]
            and rec["source"] == source
            and rec["previous"] == list(parts[:i])
        )
        if docs:
            assert (rec["package"], rec["model"]) == (
                docs[0]["package"],
                docs[0]["model"],
            )
        assert set(rec["files"]) == {p.name(k) for k in p.interval(i)}
        docs.append(rec)
    return docs


def replay(proc, source, task, entry, record, archive):
    arm = record["arm"]
    info = dict(
        arm=arm,
        elapsed=record["seconds"],
        locations=[z["location"] for z in entry["fields"]],
        fields=[z["source"]["parent"] for z in entry["fields"]],
        paper=entry["paper"],
    )
    refs = [source(x["source"]) for x in entry["fields"]]
    q = source(task["source"])
    try:
        request = excerpts.build(proc, refs, q, symbols=entry["symbols"])
    except ValueError as e:
        assert "failure" in record and str(e) == record["failure"]
        return dict(
            info,
            failure=str(e),
            valid=False,
            route="unavailable",
            stop="error",
            text=None,
            marks=0,
            steps=0,
            positions=0,
            predicted=[],
            visual_sites=0,
        )
    assert "failure" not in record
    r = record["record"]
    assert r["format"] == "EquiSymbol/ArticleReply/1" and r["limit"] == excerpts.LIMIT
    assert request.info == {k: r[k] for k in request.info}
    assert r["positions"] == len(request.prompt.ids) <= 3072
    sites = sum(m["length"] for m in r["planes"])
    if r["route"] == "symbols":
        assert (
            entry["symbols"]
            and not sites
            and r["geometry"] is None
            and r["reason"] is None
        )
    else:
        assert 0 < sites <= excerpts.MARKS + excerpts.QUERY
        assert (r["reason"] == "pictures") != entry["symbols"]
        assert len(r["geometry"]["boxes"]) == len(refs)
        assert all(
            b[2] - b[0] == excerpts.image(src).width
            and b[3] - b[1] == excerpts.image(src).height
            for b, src in zip(r["geometry"]["boxes"], refs, strict=True)
        )
    assert set(r["sha256"]) == set(conversation.CORE)
    assets = {k: archive.read(v) for k, v in r["sha256"].items()}
    steps = conversation.replay(r, assets)
    out = r["answer"]
    done = out["stop"] != "cap"
    assert done or steps == excerpts.LIMIT
    assert out["stop"] in ("stop", "close", "cap") and out["valid"] == (
        done and out["text"] is not None
    )
    assert 0 < r["seconds"] <= record["seconds"]
    return dict(
        info,
        failure=None,
        sha256=r["sha256"],
        route=r["route"],
        reason=r["reason"],
        steps=steps,
        clock=r["clock"],
        positions=r["positions"],
        visual_sites=sites,
        text=out["text"],
        stop=out["stop"],
        marks=out["size"],
        valid=bool(out["valid"] and out["text"].strip()),
        prefix=r["prefix"],
    )


def inspect(proc, records, where, parts, costs):
    with ZipFile(where) as pix:
        source = p.Gallery(pix)
        for chunk, record in enumerate(parts):
            counts = Counter()
            pins = dict(
                record["bindings"], writer=record["package"], source=record["source"]
            )
            for i in p.interval(chunk):
                clean = records[i]
                with ZipFile(s.file(record, p.name(i))) as archive:
                    submitted = emit.index(archive, pins, clean)
                    for x, r in zip(clean["calls"], submitted["calls"], strict=True):
                        replies = {}
                        for out in r["results"]:
                            arm = out["arm"]
                            a = replay(proc, source, x, x["arms"][arm], out, archive)
                            counts[a["route"]] += 1
                            replies[arm] = a
                            costs[arm]["calls"] += 1
                            costs[arm][a["route"]] += 1
                            costs[arm][a["stop"]] += 1
                            costs[arm]["steps"] += a["steps"]
                            costs[arm]["valid"] += int(a["valid"])
                        assert set(replies) == set(s.ARMS)
                        yield dict(
                            key=x["key"],
                            serial=x["serial"],
                            at=x["at"],
                            paper=clean["paper"],
                            article=i,
                            replies=replies,
                        )
                if i % 5 == 0:
                    print("replay", i, dict(counts), flush=True)
            assert sum(counts.values()) == record["attempts"]
            assert dict(counts) == record["paths"]


def main(source, *parts):
    t, b = s.begin(
        "seal",
        *emit.FILES,
        s.R / "seal.py",
        *(s.path(emit.stage(k)) for k in range(s.CHUNKS)),
    )
    assert __debug__
    torch.set_num_threads(1)
    prior = combine(source, parts)
    clean, z = p.source(source)
    with ZipFile(z) as images:
        origin, _ = p.archive()
        baseline = list(p.plan(list(p.sc.rows(origin, p.LOOK)), images))
        groups = list(chain.from_iterable(a["calls"] for a in baseline))
        for i, a in enumerate(groups):
            a.update(serial=i, order=list(p.ordering(i)))
        assert len(groups) == s.QUESTIONS and baseline == clean
    statistics = {k: Counter() for k in s.ARMS}
    proc = AutoProcessor.from_pretrained(release.ROOT, local_files_only=True)
    files = {ROWS: c.rows(s.W / ROWS, inspect(proc, clean, z, prior, statistics))}
    assert all(v["calls"] == s.QUESTIONS for v in statistics.values())
    s.finish(
        "seal",
        t,
        b,
        verified=True,
        source=source,
        parts=parts,
        stats=statistics,
        files=files,
        attempts=sum(r["attempts"] for r in prior),
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
