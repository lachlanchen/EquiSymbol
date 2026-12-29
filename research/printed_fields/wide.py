"""Unchanged wide writer on the supplied pages and the two actual question prints."""

import sys
from time import perf_counter
from zipfile import ZipFile
import torch

from research.reading_library import desk
from research.reading_paths.write import COMPANION
from research.document_eye import package
from research.document_eye.study import s
from equisymbol.document_eye import session, companion
from . import study as f, native, directory
from .study import c, prev, b


STAGE = "wide"
INK = "wide.zip"
DATA = "wide.gz"


def issue(writer, volume, at, task, blob, archive):
    begin = perf_counter()
    try:
        call = desk.emit(
            writer, volume, blob, task["supplied"], task["i"], archive, False
        )
    except ValueError as error:
        msg = str(error)
        if msg != "No readable marks were found in the question" and not msg.startswith(
            "The question has more than "
        ):
            raise
        return dict(
            query=task,
            status="input_refused",
            message=msg,
            seconds=perf_counter() - begin,
        )
    assert call["record"]["question"] == task["rgb"]
    assert call["source"] == at[task["supplied"] - 1]["rgb"]
    assert call["record"]["limit"] == companion.LIMIT == 96
    return dict(
        query=task, status="recorded", call=call, seconds=perf_counter() - begin
    )


def main(pin):
    t, bind = f.begin(
        STAGE,
        f.R / "wide.py",
        f.R / "native.py",
        f.path("directory"),
        f.path("sources"),
        *COMPANION,
        *package.contract(),
        gpu=True,
    )
    release = f.get("directory", pin)
    src = f.get("sources", release["sources"])
    queries = [r for r in native.queries(src, release) if r["task"] == "date"]
    assert len(queries) == 256 and {r["edition"] for r in queries} == {"ayto"}
    original = b.read("books", prev.BOOKS)
    pages = directory.load(pin, "ayto", release["sources"]).details
    assert not torch.cuda.is_initialized()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    energy = s.energy()
    start = perf_counter()
    rows = []
    with session.open_reader(writer=True, pin=original["reader"]) as writer:
        spec = writer.about
        doc = writer.page(f.pdf("ayto"), cache=b.file(original, "ayto.eqbook"))
        assert doc.directory["restored"] and [r["rgb"] for r in pages] == list(
            doc.identities
        )
        ready = perf_counter()

        def generate(fd):
            with ZipFile(fd, "w") as z, ZipFile(f.private(src, f.VIEWS)) as questions:
                for task in queries:
                    buf = native.read_image(questions, task)
                    rows.append(issue(writer, doc, pages, task, buf, z))
                    if len(rows) % 16 == 0:
                        print(len(rows), round(perf_counter() - ready, 3), flush=True)

        ink = c.install(f.W / INK, generate)
        measured = s.measure(energy)
    files = {INK: ink, DATA: c.rows(f.W / DATA, rows)}
    assert f.rows(dict(files=files), DATA) == c.orjson.loads(c.orjson.dumps(rows))
    f.publish(
        STAGE,
        t,
        bind,
        files=files,
        directory=pin,
        sources=release["sources"],
        model=spec,
        preload_s=ready - start,
        requested=len(rows),
        recorded=sum(r["status"] == "recorded" for r in rows),
        seconds=sum(r["seconds"] for r in rows),
        system=measured,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
