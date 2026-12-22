"""Run all registered questions through the same two networks without reading answers."""

from collections import Counter
from time import perf_counter_ns as now
import sys
import numpy as np
from zipfile import ZipFile, ZIP_DEFLATED
from equisymbol import quote_visually as public
from equisymbol.visual_dialogue import atlas_book, unavailable_forms as checking, ink
from . import source, study as s
from .study import c


def run_one(reader, book, index, image, *, clock=now):
    start = clock()
    answer = reader.answer(book, image)
    returned = clock()
    check = index.inspect(reader.selector, image, answer)
    tested = clock()
    body = answer.assets()
    encoded = clock()
    assert (answer.reply is not None) == check.returnable("raw")
    page = answer.sheet
    address = answer.decision.address
    return body, dict(
        title=answer.opening.title,
        reason=answer.opening.reason,
        route=answer.status,
        sheet=ink.visual_hash(page.picture) if page is not None else None,
        logits=answer.decision.scores,
        slot=address,
        box=page.boxes[address] if address is not None else None,
        mark=answer.reply.digest if answer.reply is not None else None,
        files={k: c.digest(v) for k, v in body.items()},
        guard=check.record(),
        elapsed=dict(
            choose=returned - start,
            guard=tested - returned,
            encode=encoded - tested,
            raw=(returned - start) + (encoded - tested),
            total=encoded - start,
        ),
    )


def responses(reader, book, index, data, z):
    seen = set()
    for i, q in enumerate(c.consume(s.REQUESTS, data["files"]["questions"])):
        query = source.picture(q)
        assert ink.visual_hash(query) == q["image"]
        sent, log = run_one(reader, book, index, query)
        for k, raw in sent.items():
            h = log["files"][k]
            if h not in seen:
                z.writestr(h, raw, compress_type=ZIP_DEFLATED)
                seen.add(h)
        if (i + 1) % 512 == 0:
            print("Answered", i + 1, flush=True)
        yield dict(**source.keys(q), image=q["image"], reply=log)


def profile(rows):
    periods = np.array(
        [
            [
                r["reply"]["elapsed"][k]
                for k in ("choose", "guard", "encode", "raw", "total")
            ]
            for r in rows
        ],
        np.int64,
    )
    a = periods / 1e6
    return dict(
        operations=[
            "select",
            "guard",
            "encode",
            "always_quote",
            "with_check_and_audit",
        ],
        med_ms=np.median(a, 0).tolist(),
        p95_ms=np.percentile(a, 95, axis=0).tolist(),
        seconds=(a.sum(0) / 1000).tolist(),
    )


def run(pin):
    t = s.start("issue")
    base, b = s.read("source", pin)
    start = now()
    with atlas_book.open_book() as book:
        opened = now()
        reader = public.load(names=book.entries)
        loaded = now()
        index = checking.reference()
        ready = now()
        with ZipFile(s.FILES, "x") as archive:
            rows = list(responses(reader, book, index, base, archive))
            size = len(archive.namelist())
    assert len(rows) == base["requests"] == 20304
    tables = {"outputs": c.rows(s.LOG, rows), "packets": c.sha(s.FILES)}
    b |= c.pins([s.R / "source.py", c.M / "unavailable_forms.py"])
    s.end(
        "issue",
        t,
        b,
        source=pin,
        queries=len(rows),
        files=tables,
        bytes=s.FILES.stat().st_size,
        archive=size,
        scores=Counter(r["reply"]["route"] for r in rows),
        load_ms=dict(
            book=(opened - start) / 1e6,
            networks_and_alphabet=(loaded - opened) / 1e6,
            inventory=(ready - loaded) / 1e6,
        ),
        dimensions=reader.dimensions(),
        headings=index.keys,
        latency=profile(rows),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
