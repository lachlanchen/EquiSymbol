"""Freeze ordinary replies and learned choices without accessing reference answers."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
import torch
from equisymbol.mixed_quotes import answer
from equisymbol.mixed_quotes.choice import BASE, POLICIES, choose
from equisymbol.open_quote.pen import Pen
from equisymbol.open_quote.pages import Book
from equisymbol.studio_ink.quote import verify
from research.marked_paragraphs import capture
from . import read, fit, study as s
from .study import c

prior = fit.observe.earlier
CODE = [
    *read.CODE,
    s.R / "write.py",
    s.E / "answer.py",
    s.M / "open_quote/pen.py",
    s.M / "studio_ink/quote.py",
    s.M / "marked_paragraphs/measure.py",
    s.M / "phrase_ink/write.py",
    s.M / "answer_runs/decoder.py",
]
REPLIES = "reply.zip"
ROWS = "reply.gz"
ARMS = (BASE, *POLICIES)


def restore():
    panel = prior.prior.read("panel", prior.s.PANEL)
    fixed = prior.first.tapes()
    body = prior.training.attach(fixed)
    assert prior.training.frozen(body) == panel["body"]
    shared = prior.emit.build(body, fixed, panel, "shared")
    extended = prior.marks.extend(fixed)
    net = prior.model.Extension.install(fixed, extended, body)
    return body, Pen(Book(extended), net, shared), panel["body"]


def save(z, raw):
    out = {k: raw[k] for k in ("text", "glyphs", "interval", "status", "stop")}
    for key in ("packet", "quote"):
        out[key] = capture.save(z, raw[key]) if raw[key] else None
    return out


def save_products(z, values):
    a = np.asarray(values, dtype="<f4")
    assert (
        a.ndim == 3
        and len(a) == 3
        and a.shape[-1] == prior.WIDTH
        and np.isfinite(a).all()
    )
    raw = a.tobytes()
    key = c.digest(raw)
    if key + ".bin" not in z.NameToInfo:
        z.writestr(
            ZipInfo(key + ".bin"), raw, compress_type=ZIP_DEFLATED, compresslevel=2
        )
    return key


def skip(status, record):
    absent = dict(
        packet=None,
        quote=None,
        text="",
        status=status,
        interval=None,
        glyphs=0,
        stop=None,
    )
    return dict(
        record,
        status=status,
        arms={k: absent for k in ARMS},
        gates={k: choose([]) for k in POLICIES},
        decisions=[],
        products=None,
        reason=status,
    )


def respond(i, row, z, source, q, j, pen, gates):
    meta = dict(
        ordinal=i,
        photo=row["photo"],
        page=row.get("page"),
        question=row["questions"][j],
        j=j,
    )
    if source is None:
        return skip("camera", meta)
    proposed = row["positions"]
    try:
        obs = answer.answer(pen, source, q, proposed)
    except ValueError as e:
        if str(e) != "Too many visual groups for a complete page and question":
            raise
        return skip("width", meta)
    base = obs.writer
    verify(source, obs.frame, base)
    req = obs.request
    products = strict = prefix = None
    diff = 0.0
    if req is not None:
        strict = answer.prefix(pen.net, req)
        prefix = c.digest(strict.astype("<f4").tobytes())
        diff = float(np.max(np.abs(strict - obs.products[0])))
        products = save_products(z, [*obs.products, strict])
    answers = {BASE: save(z, base)}
    routes = {}
    for name in POLICIES:
        gate = obs.decide(gates[name], name, strict if name == "before" else None)
        routes[name] = gate
        result = obs.result(source, proposed, gate)
        answers[name] = save(z, result)
    return dict(
        meta,
        status="complete",
        gates=routes,
        arms=answers,
        products=products,
        prefix=prefix,
        drift=diff,
        reason=obs.reason,
        register=base["register"],
        decisions=base["decisions"],
        steps=len(obs.frame.example.line),
        candidates=req.sites if req else [],
        addresses=req.actions if req else [],
    )


def main(pin):
    t, b = s.begin("write", *CODE, c.check(s.path("read"), pin), gpu=True)
    observed = s.read("read", pin)
    learned = s.read("fit", observed["fit"])
    images = list(s.rows(observed, read.DATA))
    assert len(images) == observed["total"] == 676
    board = prior.original.earlier.energy.energy()
    start = perf_counter()
    gates = {k: fit.load(learned, k) for k in POLICIES}
    body, pen, frozen = restore()
    torch.cuda.synchronize()
    loaded = perf_counter() - start
    replies = []
    identical = 0

    def write(f):
        nonlocal identical
        with ZipFile(f, "w") as z, ZipFile(s.file(observed, read.PAGES)) as pages:
            for i, row in enumerate(images):
                page = capture.get(pages, row["page"]) if row.get("page") else None
                assert len(row["questions"]) == 2
                for j, key in enumerate(row["questions"]):
                    q = capture.get(pages, key)
                    begin = perf_counter()
                    rec = respond(i, row, z, page, q, j, pen, gates)
                    replies.append(dict(rec, seconds=perf_counter() - begin))
                a, d = replies[-2:]
                if a["products"] and d["products"]:
                    assert a["prefix"] == d["prefix"]
                    assert a["gates"]["before"] == d["gates"]["before"]
                    identical += 1
                if (i + 1) % 40 == 0:
                    print(
                        i + 1,
                        len(replies),
                        round(perf_counter() - start, 2),
                        flush=True,
                    )

    files = {
        REPLIES: c.install(s.W / REPLIES, write),
        ROWS: c.rows(s.W / ROWS, replies),
    }
    assert len(replies) == 1352 and prior.training.frozen(body) == frozen
    s.finish(
        "write",
        t,
        b,
        board=board,
        load=loaded,
        read=pin,
        source=observed["source"],
        fit=observed["fit"],
        files=files,
        body=frozen,
        questions=len(replies),
        status=Counter(x["status"] for x in replies),
        prefix_identical=identical,
        maximum_prefix_drift=max(x.get("drift", 0.0) for x in replies),
        controlled=sum(x["products"] is not None for x in replies),
        stops={
            name: Counter(str(x["arms"][name]["stop"]) for x in replies)
            for name in ARMS
        },
        direct={
            name: sum(x["gates"][name]["index"] is not None for x in replies)
            for name in POLICIES
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
