"""A learned address, an actual shelf visit and fresh output pictures.

Each query observes the physical request alone. The reference index sees
one selected interval. Only the returned page and the request reach the pen.
There is no fallback to a supplied article or to another lookup.
"""

from __future__ import annotations
from collections import Counter
from contextlib import closing
from itertools import islice
import sys
from time import perf_counter
import torch

from equisymbol.learned_query import Query
from equisymbol.visual_language import VisualLanguage
from radial.ilm.library import Library
from research import locate_ilm_library as located, emit_stream_written_answers as old
from research.glyph_law.student import emit as student
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from . import train as t, transfer

PRIVATE = t.PRIVATE
PUBLIC = t.PUBLIC
VISITS = PRIVATE / "visits.jsonl.gz"
RETURNS = PRIVATE / "issued.jsonl.gz"
FREEZE = PUBLIC / "illustrations.json"
CODE = [
    *located.CODE,
    *old.BIND,
    "research/asking_with_ink/illustrate.py",
    "research/asking_with_ink/transfer.py",
    "research/emit_stream_written_answers.py",
    "research/stream_written_cases.py",
    "research/audit_stream_written_sources.py",
    "research/glyph_law/student/emit.py",
    "research/stream_exam_kit.py",
    "radial/stream_written_log.py",
    "radial/stream_written_cache.py",
    "radial/stream_written_page.py",
    "radial/ilm/small_pen.py",
    "equisymbol/model.py",
    "equisymbol/visual_language.py",
]


def binding(fit, guided):
    learned = transfer.signed(fit)
    guided_weight = student.validated("guided", guided)
    bind, registry, _ = located.sources()
    return dict(
        fit=fit,
        weights=learned["weights"],
        reader=learned["bindings"]["shared"],
        guided=guided,
        writer=guided_weight,
        library=bind,
        sources=located.SEARCH,
        code={p: sha(p) for p in sorted(set(CODE))},
        options=old.OPTIONS,
        interpreter=read(student.src.PUBLIC.parent / "fit.json")["replay"],
    ), registry


def restore(meta, device):
    r = t.require(t.READER, meta["reader"])
    model = VisualLanguage.load(
        r["file"],
        r["weights"],
        student.engine.LOCAL / "guided/writer.safetensors",
        meta["writer"],
        arm="shared",
        device=device,
    )
    model.writer.writer.spec = dict(replay=meta["interpreter"])
    q = Query.load(model.context, t.MODEL, meta["weights"])
    return model, q


def inputs(source, registry, rows):
    for i, (x, v) in enumerate(zip(located.questions(source, registry), rows, strict=True)):
        raw = x.page.cells
        assert v["uid"] == x.uid == str(i) and raw.fingerprint == v["question"]
        ref = v["reference"]
        if ref is not None:
            assert ref["question"] == raw.fingerprint
            assert 0 <= ref["left"] < ref["right"] <= len(raw)
            assert raw.take(range(ref["left"], ref["right"])).fingerprint == ref["title"]
        page = located.restore(source.joint, v)
        status = v["visit"]["status"]
        request = None
        if page is not None:
            length = len(raw) + len(page) + 6
            assert status == ("found" if length <= 4096 else "too_long")
            if length <= 4096:
                view = old.plan.app.illustrated(raw, page, source.joint)
                request = old.plan.Question(x.uid, 128, view, length)
        assert (request is not None) == (status == "found")
        yield (
            request,
            dict(
                uid=x.uid,
                question=raw.fingerprint,
                article=page.fingerprint if page else None,
                status=status,
            ),
        )


def batches(registry, source, saved, writer, events):
    cache = old.CameraCache(
        writer.camera, capacity=old.OPTIONS["cache_bytes"], maximum=old.OPTIONS["max_items"]
    )
    gen = inputs(source, registry, saved)
    n = 0
    while group := list(islice(gen, old.OPTIONS["lookahead"])):
        active = [x for x, _ in group if x is not None]
        output = iter(old.evaluate(active, writer, cache))
        for p, meta in group:
            raw = None
            if p is not None:
                answer = next(output)
                raw = old.record.write(p.page, answer)
                assert old.record.read(p.page, raw) == answer
            old.tally(events, raw)
            n += 1
            yield dict(**meta, reply=raw)
        assert next(output, None) is None
        print("illustrations", n, flush=True)
    assert n == 1024


def validate(rows, sig):
    events = Counter()
    for n, (v, x) in enumerate(zip(rows, load_rows(RETURNS, sig), strict=True), 1):
        assert v["uid"] == x["uid"] == str(n - 1) and v["question"] == x["question"]
        assert x["status"] == v["visit"]["status"]
        assert x["article"] == v["visit"].get("source")
        assert (x["reply"] is not None) == (x["status"] == "found")
        old.tally(events, x["reply"])
    assert n == 1024
    return events


def verified(pin):
    doc = t.require(FREEZE, pin)
    m = doc["bindings"]
    binding_now, registry = binding(m["fit"], m["guided"])
    assert m == binding_now
    visits = list(load_rows(VISITS, doc["visits"]))
    assert doc["events"] == validate(visits, doc["returns"])
    return doc, visits, registry


def execute(fit, guided):
    start = perf_counter()
    t.cuda()
    if any(path.exists() for path in (FREEZE, VISITS, RETURNS)):
        raise FileExistsError("Retain all original questions, visits and answers")
    inputs_pin, registry = binding(fit, guided)
    source = located.plan.Sources()
    with t.job(0.78) as run, torch.inference_mode():
        assert run.world == 1
        b = t.energy(run.gpus)
        model, query = restore(inputs_pin, run.device)
        inventory = model.inventory()
        assert inventory["locked"] and inventory["reader_weights"] == query.reader.fit
        inventory.update(
            task_vector=query.vector.numel(), with_query=inventory["total"] + query.vector.numel()
        )
        storage = read(located.Path(located.plan.app.BASE))["library"]
        resources = {s: located.Path(storage[s]).stat().st_size for s in ("file", "pictures")}
        with closing(old.plan.app.library()) as shelf:
            library = Library(query, located.Index(shelf, source.joint), model=model.context)
            log = dict(ready_seconds=perf_counter() - start)
            ledger = save_rows(VISITS, located.project(source, registry, library, log))
        vis = list(load_rows(VISITS, ledger))
        assert len(vis) == 1024
        counts = Counter(v["visit"]["status"] for v in vis)
        print("visits", dict(counts), round(perf_counter() - start, 2), flush=True)
        events = Counter()
        tick = perf_counter()
        answers = save_rows(RETURNS, batches(registry, source, vis, model.writer.writer, events))
        torch.cuda.synchronize()
        elapsed = perf_counter() - tick
        terminal = t.energy(run.gpus)
        assert events == validate(vis, answers)
        assert binding(fit, guided)[0] == inputs_pin
        write(
            FREEZE,
            dict(
                bindings=inputs_pin,
                visits=ledger,
                returns=answers,
                events=events,
                counts=counts,
                issued=counts["found"],
                reused=0,
                search=log,
                shelf_bytes=resources,
                inventory=inventory,
                writing_seconds=elapsed,
                before=b,
                after=terminal,
                cost=t.admission(start),
            ),
        )
        print("terminal", sha(FREEZE), flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
