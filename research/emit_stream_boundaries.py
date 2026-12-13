"""Four title choices and the answers produced by their exact pages."""

from __future__ import annotations
import os
import sys
import time
import torch

from radial import stream_boundary as boundary
from radial.stream_excerpt import Book, restore as visual_reader
from research import emit_stream_spot as first
from research import emit_stream_phrase as varied
from research import emit_stream_quotation as excerpt
from research.stream_boundary_panel import (
    HOME,
    PUB,
    PANEL,
    Q,
    PRACTICE,
    inputs,
    sha,
    read,
    write,
    h,
    reader,
    INDEX,
)
from research.project_stream_boundary_sources import PROJECTION, RECORD
from research.train_stream_boundaries import valid
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_exam_kit import load_rows, save_rows

BASELINE = "ea7e1d0d0d86b1e5d72979c1073666312484ea47f2d55ecfe71eaedbd7f3794d"
QUOTER = "0fbac7636cc84134adcacd24874bb24bbc1f3e7dd6abed78542d063a0f90382d"
PROJECTION_ID = "c1deaee0d643d85e5ac226695139e9d0084fc119e54fa79c32669ba19d759823"
ARMS = ("spell", "varied", "boundary", "catalogue")
FULL = PRACTICE[:2]
INTERVENTIONS = ("supplied", "exchanged", "marked", "donor")
FREEZE = PUB / "freeze.json"
CODE = [
    "research/emit_stream_boundaries.py",
    "research/project_stream_boundary_sources.py",
    "research/emit_stream_phrase.py",
    "research/emit_stream_spot.py",
    "research/emit_stream_quotation.py",
    "research/train_stream_boundaries.py",
    "radial/stream_spot.py",
    "radial/stream_phrases.py",
    "radial/stream_boundary.py",
    "radial/stream_indication.py",
    "radial/stream_excerpt.py",
    "radial/stream_illustrated_writer.py",
    "radial/stream_quotation.py",
]


def settings(panel, fit):
    assert __debug__ and sha(PANEL) == panel
    info = read(PANEL)
    tr = valid(fit)
    old = varied.valid(BASELINE)
    assert tr["params"] == old["params"]
    assert sha(RECORD) == PROJECTION_ID
    assert read(RECORD) == dict(
        panel=panel,
        program=sha(CODE[1]),
        input=info["truth"],
        sources=sha(PROJECTION),
        count=len(info["quotations"]),
    )
    assert sha(excerpt.CHOICE) == QUOTER and "match" in read(excerpt.CHOICE)["runs"]
    writer = first.settings(first.OLD, first.AUTH, first.BASE)
    return dict(
        panel=panel,
        fit=fit,
        old=BASELINE,
        quote=QUOTER,
        quotation_mode="match",
        writer=writer,
        projection=PROJECTION_ID,
        files={p: sha(p) for p in CODE},
        indices={k: read(INDEX / (k + ".json"))["index"] for k in ["fit", "test"]},
    )


def respond(a, writer, book, model, q, pages, tag):
    issued = {}
    visit = {}
    cache = {}
    begin = time.perf_counter()
    visit["spell"] = writer.consult(q)
    prior = time.perf_counter()
    visit["varied"] = model["varied"].consult(q)
    middle = time.perf_counter()
    visit["boundary"], visit["catalogue"], log = boundary.compare(a, model["boundary"].locator, q)
    last = time.perf_counter()
    cost = dict(spell=prior - begin, varied=middle - prior, both=last - middle)
    for k, item in visit.items():
        page = item.page
        found = page.head if page else None
        r = dict(
            call=item.title.trace(True),
            title=first.wire(a.joint, item.title.result.visual),
            literal=item.literal,
            found=found,
            entry=h(page.text()) if page else None,
        )
        if tag["route"] in FULL:
            if found in cache:
                r.update(reuse=cache[found])
            else:
                start = time.perf_counter()
                reply = writer.write(q, item)
                dt = time.perf_counter() - start
                out = first.store(a, reply)
                trace = out.pop("trace")
                assert trace["call"] == r["call"] and out.pop("title") == r["title"]
                r.update(reply={**out, **{s: trace[s] for s in ("illustrations", "answer")}}, seconds=dt)
                cache[found] = k
        issued[k] = r
    quoted = {}
    if pages is not None:
        rendered = {
            k: a.joint.alphabet.spelling.render(v.page.text().encode()) if v.page else None
            for k, v in visit.items()
        }
        for cond, source in {**rendered, **pages}.items():
            begin = time.perf_counter()
            answer = book.quote(q.query.folio, source)
            quoted[cond] = dict(
                trace=answer.trace(),
                wire=excerpt.wire(a.joint, answer.visual),
                seconds=time.perf_counter() - begin,
            )
    return dict(results=issued, boundaries=log, cost=cost, quotation=quoted)


def query(a, writer, book, models, row, pages):
    tag = row["tag"]
    t = time.perf_counter()
    q = first.intake(a, tag, row["body"])
    captured = first.capture(q)
    dt = time.perf_counter() - t
    streams = [first.wire(a.joint, q.query.folio)]
    if q.question is not None:
        streams.append(first.wire(a.joint, q.seen.folio))
    result = respond(a, writer, book, models, q, pages, tag)
    return dict(tag=tag, camera=dt, source=captured, streams=streams, **result)


def location(i):
    path = HOME / "records" / f"{i:04d}.jsonl.gz"
    return path, path.with_suffix(".seal")


def restore_row(i, tag, binding, stamp):
    file, mark = location(i)
    assert sha(mark) == stamp
    rec = read(mark)
    assert rec["tag"] == tag and rec["binding"] == binding and rec["owner"]
    (v,) = load_rows(file, rec["rows"])
    route = tag["route"]
    assert v["tag"] == tag and tuple(v["results"]) == ARMS
    for k, y in v["results"].items():
        if route in FULL:
            if "reuse" in y:
                key = y["reuse"]
                before = v["results"][key]
                assert ARMS.index(key) < ARMS.index(k) and "reply" in before and "reply" not in y
                assert before["found"] == y["found"] and before["entry"] == y["entry"]
            else:
                assert y["reply"]["answer"] and y["reply"]["visual"]
        else:
            assert not {"reply", "reuse"}.intersection(y)
    assert set(v["quotation"]) == (set(ARMS + INTERVENTIONS) if route in Q else set())
    for item in v["quotation"].values():
        assert item["trace"] and item["wire"]
    return v


def prepared(a, r, meta):
    extra = dict(
        meta,
        questions=[
            dict(x, mark=excerpt.mark(r["i"], j).digest) for j, x in enumerate(meta["questions"])
        ],
    )
    _, sources = excerpt.observed(a, r, extra)
    assert tuple(sources) == INTERVENTIONS
    return sources


def main(panel, fit):
    if FREEZE.exists() or not __debug__:
        raise ValueError("Already sealed or missing checks")
    t = time.perf_counter()
    cfg = settings(panel, fit)
    pin = h(str(sorted(cfg.items())))
    tasks = inputs(panel)
    source = read(PANEL)
    pages = read(PROJECTION)
    owner = os.environ["INVOCATION_ID"]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with job(0.75) as gpu:
        assert gpu.world == 1
        a, card = first.Model.load(
            first.DEPLOY, device=gpu.device, expected=cfg["writer"]["parent"]["card"]
        )
        outputs = []
        home = a.model.shelf
        try:
            author = first.Illustrator.attach(a, card, first.AUTH)
            original = varied.restore(BASELINE, device=gpu.device)
            candidate = boundary.restore(fit, device=gpu.device)
            models = dict(
                varied=first.Reader(author, original), boundary=first.Reader(author, candidate)
            )
            book = Book(
                a,
                candidate,
                visual_reader(QUOTER, a.joint.alphabet.spelling, mode="match", device=gpu.device),
            )
            with reader("test", pictures=False) as test:
                indices = dict(fit=home, test=test)
                assert {k: s.identity for k, s in indices.items()} == cfg["indices"]
                for i, (row, m) in enumerate(zip(tasks, source["cases"], strict=True)):
                    tag = row["tag"]
                    a.model.shelf = indices[m["index"]]
                    f, record = location(i)
                    if not record.exists():
                        intervention = None
                        if tag["route"] in Q:
                            j = tag["ordinal"]
                            assert (
                                pages[j]["questions"][Q.index(tag["route"])] == row["body"]["sentence"]
                            )
                            intervention = prepared(a, pages[j], source["quotations"][j])
                        v = query(a, author, book, models, row, intervention)
                        f.parent.mkdir(parents=True, exist_ok=True)
                        write(record, dict(binding=pin, tag=tag, rows=save_rows(f, [v]), owner=owner))
                    stamp = sha(record)
                    restore_row(i, tag, pin, stamp)
                    outputs.append(stamp)
                    if i in (0, 1, 255, 256, 542, 798, 799) or (i + 1) % 50 == 0:
                        print(
                            "emitted", i + 1, len(tasks), round(time.perf_counter() - t, 2), flush=True
                        )
        finally:
            a.model.shelf = home
            a.close()
        bill = resources(t)
        assert not bill["swap"] and bill["allocated"] <= 19 * 2**30 and settings(panel, fit) == cfg
        write(FREEZE, dict(settings=cfg, digest=pin, owner=owner, cost=bill, files=outputs))
        print("sealed", sha(FREEZE), bill, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
