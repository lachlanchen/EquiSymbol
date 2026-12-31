"""Read a whole file before opening the labels. The shared view is private to one page."""

from base64 import b64decode
from contextlib import nullcontext
from itertools import groupby
from time import perf_counter
from zipfile import ZipFile
import sys
import torch

from equisymbol.day import workbook as w
from equisymbol.number_session import Numbers
from equisymbol import paragraph_reader as p
from research.paragraph_arithmetic import emit as e
from . import study as s
from .study import c


def dependencies():
    return [
        s.R / "serve.py",
        s.R / "panel.py",
        *e.dependencies(),
        s.path("panel"),
        s.E / "mark_sheet.py",
        s.E / "number_session.py",
        s.E / "day/workbook.py",
        s.E / "page_packets.py",
        c.check(s.prev.W / "places.safetensors", s.STATE),
    ]


def load():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert not torch.cuda.is_initialized()
    return p.Calculator.load(
        s.prev.W / "places.safetensors", pin=s.STATE, arm="places", device="cpu"
    )


def groups(doc, view, images):
    def picture(key):
        if not key:
            return None
        x = images.read(key)
        assert c.digest(x) == key
        return x

    for i, it in groupby(s.rows(doc, "sources.gz"), key=lambda r: r["article"]):
        rows = list(it)
        assert all(
            r["printed"] == rows[0]["printed"] and r["page"] == rows[0]["page"]
            for r in rows
        )
        page = picture(rows[0]["printed"]) if view == "pictured" else rows[0]["page"]
        yield (
            i,
            page,
            [
                (r, picture(r["query"]) if view == "pictured" else r["question"])
                for r in rows
            ],
        )


def invoke(model, page, q, session, images=None):
    if q is None or page is None:
        return dict(failure="typeface"), None
    record = w.Record()
    try:
        if session is None:
            data = w.calculation(model, page, q, record, None)
            detail = None
        else:
            detail = session.inspect(q)
            data = detail.issue(record)
    except (ValueError, w.BadInput) as e:
        return dict(failure=type(e).__name__, reason=str(e)[:99]), None
    if images is not None:
        for key, value in record.blobs.items():
            if key not in images.stored:
                assert images.add(b64decode(value, validate=True)) == key
    return dict(failure=None, strips=record.strips, **data), detail


def identical(a, b):
    left, right = map(dict, (a, b))
    x, y = left.pop("mass", None), right.pop("mass", None)
    assert left == right and (x is None) == (y is None)
    return abs(float(x) - float(y)) if x is not None else 0.0


def start_page(model, page):
    if page is None:
        return nullcontext(None)
    try:
        return Numbers(model, page)
    except (ValueError, w.BadInput) as exc:
        # Preserve unreadable pages as failures. Compare their raw errors with fresh calls.
        return nullcontext(dict(failure=type(exc).__name__, reason=str(exc)[:99]))


@torch.inference_mode()
def emit(cases, kind, model, images):
    cache = {}
    for article, page, group in cases:
        t = perf_counter()
        with start_page(model, page) as sequence:
            opening = perf_counter() - t
            for z, (row, q) in enumerate(group):
                t = perf_counter()
                err = isinstance(sequence, dict)
                if err and q is not None:
                    full, detail = sequence, None
                else:
                    full, detail = invoke(model, page, q, sequence, images)
                work = perf_counter() - t
                summary = sequence.extra_bytes if isinstance(sequence, Numbers) else 0
                fresh = None
                if z in (0, len(group) - 1):
                    other, _ = invoke(model, page, q, None)
                    fresh = identical(full, other)
                output = None
                if detail is not None:
                    output = e.outcomes(
                        kind,
                        detail.view,
                        detail.points,
                        detail.prediction,
                        model.pen,
                        images,
                        cache,
                    )
                    best = output["answers"]["ordinary"]
                    assert (
                        best["output"]["packet"] == full["strips"]["answer"]["packet"]
                    )
                    assert best["operation"] == full["action"]
                yield dict(
                    i=row["i"],
                    article=article,
                    id=row["id"],
                    result=full,
                    trace=output,
                    comparison=fresh,
                    extra=summary,
                    opening=opening if not z else 0.0,
                    work=work,
                )
        if article % 10 == 9:
            print(kind, article + 1, len(images.stored), flush=True)


def main(kind, pin):
    assert kind in s.TYPES
    t, b = s.start(kind, *dependencies())
    panel = s.signed("panel", pin)
    before = perf_counter()
    engine = load()
    load_seconds = perf_counter() - before
    ledger = []

    def write(f):
        with ZipFile(s.file(panel, "inputs.zip")) as bank, ZipFile(
            f, "w", allowZip64=True
        ) as dst:
            pictures = e.panel.Images(dst)
            ledger.extend(emit(groups(panel, kind, bank), kind, engine, pictures))

    # Generator contexts must stay in inference mode when advancing.
    with torch.inference_mode():
        ink = c.install(s.W / (kind + ".zip"), write)
    assert [a["i"] for a in ledger] == list(range(947))
    delta = [a["comparison"] for a in ledger if a["comparison"] is not None]
    assert len(delta) >= 75
    s.finish(
        kind,
        t,
        b,
        panel=pin,
        weights=s.STATE,
        load_s=load_seconds,
        requests=len(ledger),
        failed=sum(bool(a["result"]["failure"]) for a in ledger),
        checks=len(delta),
        mass_gap=max(delta),
        peak_bytes=max(a["extra"] for a in ledger),
        work_s=sum(a["work"] for a in ledger),
        open_s=sum(a["opening"] for a in ledger),
        files={kind + ".zip": ink, kind + ".gz": c.rows(s.W / (kind + ".gz"), ledger)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
