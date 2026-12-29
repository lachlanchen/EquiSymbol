"""One photographed question, a printed series and a fact on one GPU.

The detector sees the same physical sheet as the writer. Submitting the
original question at a fixed page is the only entry point to the writer.
Only the printed packet and the precommitted page addresses are opened.
"""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo

import torch
from equisymbol.document_eye import (
    inquiry,
    session,
    pages,
    history_release,
    books,
    book_plates,
    loan,
    runtime,
    postings,
)
from research.reading_library import write as w
from research.reading_paths.write import COMPANION
from research.document_eye.study import s

from . import study as t, questions
from .study import c


STAGE = "write"
REQUESTS = "3de3234d9c2dee4b3a685f9045cf4aaf2b41d86e8f629af1877a34090a7f21b3"
DESK = "f7080eb018cb2e3541b9bbaf6cf8484790f1bd71de447f397558a138afe01f07"
LEDGER = "observations.gz"
MEDIA = "ink.zip"


def attachment(archive, path, files):
    hashes = {}
    for k, v in files.items():
        assert k not in hashes and "/" not in k
        archive.writestr(ZipInfo(path + k), v)
        hashes[k] = c.digest(v)
    return hashes


def one(app, columns, archive, row, page, photo, ink, prefix, writing):
    start = perf_counter()
    rgb, address, col = inquiry.evidence(columns, row["book"], page)
    seen = perf_counter()
    assert address["rgb"] == pages.identity(rgb)
    if col:
        assert attachment(archive, prefix, col.files) == col.record["sha256"]
    result = dict(
        address=address,
        plate=col.record if col else None,
        camera_s=seen - start,
        written=None,
        wide_s=0.0,
    )
    if writing:
        before = perf_counter()
        reply = app.ask(photo, page=rgb, mode="wide")
        result["wide_s"] = perf_counter() - before
        rec = reply.record
        a = rec["written"]["wide"]
        assert a["budget"] == 2560 and a["writer"] == "ink"
        assert a["question"] == rec["evidence"]["question"]["rgb"] == ink
        assert a["view"] == rec["evidence"]["source"]["rgb"] == address["rgb"]
        core = attachment(
            archive, prefix, {k: reply.files["wide-" + k] for k in w.CORE}
        )
        assert core == {k: a["files"][k] for k in w.CORE}
        result["written"] = {**a, "files": core}
    return result


def run(out, app, iq, reqs, roster, ledger):
    with ZipFile(t.file(reqs, questions.PRINT)) as bank, ZipFile(out, "w") as archive:
        for i, row in enumerate(roster):
            start = perf_counter()
            edition = row["book"]
            assert edition == t.BOOKS[i // 24]
            photos = {
                k: questions.read_packet(reqs, bank, i, k) for k in questions.FRAMES
            }
            report = {}
            for k in ("standard", "changed"):
                read = iq.search(photos[k], edition, pictured=True, trace=True)
                report[k] = read.report
                assert read.report["query"] == pages.identity(photos[k])
            tick = perf_counter()
            named = iq.columns.locate(photos["named"], edition)
            seen = perf_counter()
            choice = named.selection["answer"]
            addresses = {k: report["standard"][k] for k in t.RANK}
            partner = (i // 24) * 24 + (i + 1) % 24
            assert roster[partner]["book"] == edition
            addresses.update(
                given=row["page"],
                exchanged=roster[partner]["page"],
                named=choice["page"] if choice is not None else None,
            )
            assert addresses["given"] != addresses["exchanged"]
            written = {addresses[key] for key in t.ARMS}
            physical = {}
            for page in sorted(set(addresses.values()) - {None}):
                physical[str(page)] = one(
                    app,
                    iq.columns,
                    archive,
                    row,
                    page,
                    photos["standard"],
                    report["standard"]["query"],
                    f"{i}/{page}/",
                    page in written,
                )
            record = dict(
                i=i,
                key=row["id"],
                edition=edition,
                queries=report,
                addresses=addresses,
                named=dict(
                    proposal=named.request,
                    selection=named.selection,
                    seconds=seen - tick,
                ),
                actual=physical,
                seconds=perf_counter() - start,
            )
            # Confirm lossless serialization before releasing the in-memory page.
            c.orjson.dumps(record)
            ledger.append(record)
            print(
                i + 1,
                len(roster),
                len(physical),
                round(record["seconds"], 3),
                flush=True,
            )


def main(pin):
    assert pin == REQUESTS
    package = c.check(c.BASE / "document-eye" / "package.json", DESK)
    start, bindings = t.begin(
        STAGE,
        t.path(questions.STAGE),
        t.R / "write.py",
        t.R / "questions.py",
        package,
        t.A / "kernel.json",
        "research/formal/HistoryInquiry.lean",
        *COMPANION,
        *(
            t.S / (name + ".py")
            for name in [
                "runtime",
                "pages",
                "history",
                "history_release",
                "inquiry",
                "routes",
                "library",
                "books",
                "plate_index",
                "book_plates",
                "loan",
                "postings",
            ]
        ),
        gpu=True,
    )
    q = t.read(questions.STAGE, pin)
    roster = t.read("reservation", q["reservation"])["cases"]
    assert len(roster) == len(q["images"]) == 48
    names = books.personal()
    postings.verify_release()
    assert not torch.cuda.is_initialized()
    torch.set_float32_matmul_precision("highest")
    before = s.energy()
    now = perf_counter()
    ledger = []
    with session.open_reader(
        writer=True, pin=c.read(package)["files"][runtime.NAME], shelf=True
    ) as app:
        model = perf_counter()
        plates = book_plates.Desk.load(history_release.RECOUNT, items=names)
        listed = {plates.details[e]["name"] for e in t.BOOKS}
        bundle = books.restore(app, [d for d in names if d.name in listed])
        shelf = loan.Books(zip(bundle.names, bundle.volumes, strict=True))
        iq = inquiry.Inquiry(app.eye, plates, shelf)
        assert set(iq.names) == set(t.BOOKS) and len(iq.names) == 2
        ready = perf_counter()
        meta = app.about
        footprint = torch.cuda.memory_allocated()
        print("resident", footprint, flush=True)
        media = c.install(t.W / MEDIA, lambda out: run(out, app, iq, q, roster, ledger))
        energy = s.measure(before)
        encoded = shelf.encoder.parameters
    assert len(ledger) == 48
    files = {MEDIA: media, LEDGER: c.rows(t.W / LEDGER, ledger)}
    counts = Counter(
        k for row in ledger for k, p in row["addresses"].items() if p is not None
    )
    physical = [x for r in ledger for x in r["actual"].values()]
    t.publish(
        STAGE,
        start,
        bindings,
        questions=pin,
        files=files,
        about=meta,
        prior=history_release.RECOUNT,
        encoder=encoded,
        requests=len(ledger),
        routes=counts,
        unique_per_request=sum(len(r["actual"]) for r in ledger),
        wide=sum(z["written"] is not None for z in physical),
        columns=sum(z["plate"] is not None for z in physical),
        logical=sum(counts[k] for k in t.ARMS),
        decisions_from_images=True,
        writer_restore_s=model - now,
        indices_and_optics_s=ready - model,
        resident=footprint,
        energy=energy,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
