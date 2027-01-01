"""Collect screenshots, typed pages and displaced screenshots with no reference input."""

from pathlib import Path
import os
import sys
import time
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from tools.read_glyphs import Reader

from . import study as s
from .study import book, c

PACKETS = "packets.zip"
RECORDS = "readings.jsonl.gz"


def call(engine, page, question, archive, address):
    start = time.perf_counter()
    try:
        reply = engine.read(page, question)
    except ValueError as exc:
        return dict(
            wall=time.perf_counter() - start, error=str(exc), repeat=False, record=None
        )
    wall = time.perf_counter() - start
    name = address + ".eqr"
    archive.writestr(name, reply.eqr)
    assert c.digest(reply.eqr) == reply.record["eqr_sha256"]
    assert reply.record["text"] == reply.text
    t = time.perf_counter()
    try:
        same = engine.read(reply.eqr)
    except ValueError as exc:
        return dict(
            wall=wall,
            record=reply.record,
            repeat=False,
            reuse_wall=time.perf_counter() - t,
            reuse_error=str(exc),
            packet=name,
        )
    reuse = time.perf_counter() - t
    archive.writestr(address + ".reuse.eqr", same.eqr)
    exact = (
        reply.eqr == same.eqr
        and reply.text == same.text
        and reply.original.payload == same.original.payload
        and reply.proposed.payload == same.proposed.payload
    )
    return dict(
        wall=wall,
        record=reply.record,
        packet=name,
        repeat=exact,
        reuse_wall=reuse,
        reuse_sha256=c.digest(same.eqr),
        reuse_text=same.text,
    )


def main(reservation, release):
    t, b = s.begin(
        "outputs",
        s.R / "emit.py",
        "tools/read_glyphs.py",
        book.E / "local.cjs",
        c.check(s.path("reservation"), reservation),
        c.check(book.path("python"), release),
    )
    plan = s.read("reservation", reservation)
    cli = book.read("python", release)
    app = book.read("site", cli["site"])
    assert s.EXPORT == app["export"]
    model = book.read("export", s.EXPORT)
    assert cli["model"] == app["spec"]["sha"] == model["files"]["open-reader.eqm"]
    picture = {x["id"]: p for x, p, _ in s.pages(plan)}
    assert len(picture) == 24
    ledger = []
    with TemporaryDirectory(dir=s.W) as work, ZipFile(s.W / PACKETS, "x") as stream:
        folder = Path(work)
        os.link(book.file(model, "open-reader.eqm"), folder / app["spec"]["file"])
        start = time.perf_counter()
        with Reader(model_dir=folder) as reader:
            warm = time.perf_counter() - start
            for case, image, paragraph in s.pages(plan):
                for side, question in enumerate(case["queries"]):
                    for arm, content in zip(
                        s.ARMS, (image, paragraph, picture[case["donor"]]), strict=True
                    ):
                        name = "%s.%d.%s" % (case["id"], side, arm)
                        data = call(reader, content, question, stream, name)
                        uid = case["donor"] if arm == "exchange" else case["id"]
                        ledger.append(
                            dict(
                                id=case["id"],
                                lang=case["lang"],
                                source=uid,
                                side=side,
                                arm=arm,
                                **data,
                            )
                        )
                print(
                    "museum",
                    case["id"],
                    len(ledger),
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    assert len(ledger) == 144
    files = {RECORDS: c.rows(s.W / RECORDS, ledger), PACKETS: c.sha(s.W / PACKETS)}
    s.finish(
        "outputs",
        t,
        b,
        files=files,
        n=len(ledger),
        reservation=reservation,
        cli=release,
        model=cli["model"],
        restore_s=warm,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
