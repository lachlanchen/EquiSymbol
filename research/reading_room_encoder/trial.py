"""Hold one existing writer, search the shelf and write from the selected pixels."""

from time import perf_counter
import sys
from zipfile import ZipFile, ZipInfo
from tempfile import TemporaryDirectory

import numpy as np
import torch
from radial.stream_folio import png
from equisymbol.document_eye import session, conversation, loan, books, postings, pages
from research.document_eye import package
from research.document_eye.study import s
from research.reading_paths.write import COMPANION
from . import study as a, prepare
from .study import c, v

STAGE = "trial"
DATA = "records.gz"
PAGES = "trial.npz"
INK = "replies.zip"


def tamper(path, pdf, rgb):
    with TemporaryDirectory(dir=path.parent) as folder:
        p = path.__class__(folder) / "bad.eqpages"
        r = bytearray(path.read_bytes())
        r[len(r) // 2] ^= 1
        p.write_bytes(r)
        for task, request in ((p, pdf), (path, "0" * 64)):
            try:
                loan.read(task, request, rgb)
            except ValueError:
                continue
            raise AssertionError("Damaged observation accepted")


def new_pdf(app, encoder):
    t = perf_counter()
    volume = app.page(c.check(a.WORK, a.PRINT))
    assert loan.source(volume) == a.PRINT and len(volume.identities) == 16
    ready = perf_counter()
    # Isolate the new build. This always exercises the actual constructor.
    frame = loan.build(volume, encoder)
    path = loan.save(loan.DIRECTORY, a.PRINT, frame)
    built = perf_counter()
    restored = loan.restore(volume, encoder)
    done = perf_counter()
    assert np.array_equal(restored.vectors, frame.vectors)
    tamper(path, a.PRINT, volume.identities)
    return dict(
        index=path.name,
        n=16,
        sha256=c.sha(path),
        size=path.stat().st_size,
        observed_s=ready - t,
        project_s=built - ready,
        restore_s=done - built,
        changed_source_refused=True,
        damage_refused=True,
    )


def attach(z, path, items):
    values = {}
    for k, b in items.items():
        z.writestr(ZipInfo(path + k), b)
        values[k] = c.digest(b)
    return values


def requests(out, app, library, cues, ledger, arrays):
    chat = conversation.Conversation(app)
    with ZipFile(out, "w") as bank:
        for i in a.FIRST:
            source = cues[i]
            pictured = app.eye.question(source).picture
            raw = png(pictured)
            assert pages.identity(pages.photo(raw)) == pages.identity(pictured)
            ask = attach(bank, f"{i}/", {"ask.png": raw})
            for mode in a.SPEC:
                q = source if mode == "joint_typed" else raw
                t = perf_counter()
                found, vec = library.select(app.eye, q, method=mode)
                started = perf_counter()
                pick = found.entry()
                visible = found.page()
                assert pick["rgb"] == visible.key == pages.identity(visible.picture)
                assert found.question == pages.identity(pictured)
                prefix = f"{i}/{mode}/"
                arrays.append((vec, found.order, found.scores))
                row = dict(
                    i=i,
                    mode=mode,
                    query=found.question,
                    typed=c.digest(source),
                    first=pick,
                    ties=int(
                        np.count_nonzero(found.scores == found.scores[found.order[0]])
                    ),
                    source=ask,
                    timing=dict(
                        search=found.seconds,
                        vector=found.work["encoder"],
                        open=perf_counter() - started,
                    ),
                )
                if i % 8 == 0:
                    reply = app.ask(q, page=visible, mode="wide")
                    record = reply.record["written"]["wide"]
                    assert (
                        record["view"] == visible.key
                        and record["question"] == found.question
                    )
                    files = {
                        k: reply.files["wide-" + k]
                        for k in (*record["files"], *record["trace"]["files"])
                    }
                    row["wide"] = dict(record=record, files=attach(bank, prefix, files))
                    row["timing"]["end_to_end"] = perf_counter() - t
                    if mode == "joint_typed":
                        try:
                            data = chat.ask(source, page=visible.picture)
                            assert data.record["page"]["rgb"] == visible.key
                            attach(bank, f"{i}/ordinary/", data.files)
                            row["ordinary"] = data.record
                        finally:
                            chat.reset()
                assert all(
                    p.device.type == "cpu"
                    for p in library.encoder.model.host.parameters()
                )
                row["resident"] = torch.cuda.memory_allocated()
                ledger.append(row)
            print("question", i, "peak", torch.cuda.max_memory_allocated(), flush=True)


def main(pin):
    t, bind = a.begin(
        STAGE,
        a.path("index"),
        a.R / "prepare.py",
        a.R / "trial.py",
        a.S / "conversation.py",
        a.S / "postings.cpp",
        c.check(a.WORK, a.PRINT),
        *COMPANION,
        *package.contract(),
        gpu=True,
    )
    directory = a.read("index", pin)
    for k in directory["files"]:
        a.file(directory, k)
    base, items, _ = prepare.inputs(directory["install"])
    _, _, cues, _ = v.books(c.sha(a.b.path("books")))
    postings.verify_release()
    assert not torch.cuda.is_initialized()
    torch.set_float32_matmul_precision("highest")
    before = s.energy()
    tic = perf_counter()
    ledger = []
    arrays = []
    with session.open_reader(writer=True, pin=base["reader"], shelf=True) as app:
        meta = app.about
        model_t = perf_counter()
        bundle = books.restore(app, items)
        shelf_t = perf_counter()
        lib = loan.Books(zip(bundle.names, bundle.volumes, strict=True))
        ready = perf_counter()
        start_alloc = torch.cuda.memory_allocated()
        print("one card", meta["writer"]["parameters"], start_alloc, flush=True)
        archive = c.install(
            a.W / INK, lambda out: requests(out, app, lib, cues, ledger, arrays)
        )
        inquiry = s.measure(before)
        paper = new_pdf(app, lib.encoder)
        full = s.measure(before)
    assert len(ledger) == 36
    vectors, orders, values = map(np.stack, zip(*arrays, strict=True))
    files = {
        INK: archive,
        DATA: c.rows(a.W / DATA, ledger),
        PAGES: c.install(
            a.W / PAGES,
            lambda out: np.savez(out, vectors=vectors, orders=orders, values=values),
        ),
    }
    assert c.orjson.dumps(
        a.rows(dict(files=files), DATA), option=c.orjson.OPT_SORT_KEYS
    ) == c.orjson.dumps(ledger, option=c.orjson.OPT_SORT_KEYS)
    a.publish(
        STAGE,
        t,
        bind,
        index=pin,
        files=files,
        about=meta,
        encoder=lib.encoder.parameters,
        requests=len(ledger),
        wide=sum("wide" in r for r in ledger),
        ordinary=sum("ordinary" in r for r in ledger),
        article=paper,
        load_writer_s=model_t - tic,
        load_native_s=shelf_t - model_t,
        load_encoder_s=ready - shelf_t,
        allocated=start_alloc,
        peak_after_release=max(r["resident"] for r in ledger),
        during_requests=inquiry,
        complete=full,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
