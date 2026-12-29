"""Read the first returned page with the same local wide writer.

The writer receives only two images. The earlier answer set is used as a
content-addressed cache, keyed inside one question by source pixels.
"""

from time import perf_counter
from zipfile import ZipFile
import sys

import torch
from equisymbol.document_eye import session
from research.reading_library import desk, book_result
from research.document_eye import package
from research.document_eye.study import s
from . import order, native, study as v
from .study import b, c, ed

STAGE = "write"
CONTACT = "ink.zip"
REQUESTS = "calls.gz"


def inputs(pin, previous):
    fixed = v.read(order.STAGE, pin)
    assert fixed["modes"] == list(v.MODES)
    addresses = v.arrays(fixed, order.FILE)["global"][:72, :, 0]
    assert addresses.shape == (72, len(v.MODES))
    base, _, cues, _ = v.books(fixed["books"])
    old = b.read("book-write", previous)
    assert old["books"] == fixed["books"]
    _, cache, _ = book_result.replay(previous)
    planned = list(v.rows(v.read("vectors", fixed["vectors"]), "books.gz"))
    pictures = [x["source"] for x in planned if x["kind"] == "pages"]
    questions = [x["source"] for x in planned if x["kind"] == "picture"]
    assert len(pictures) == 5657 and len(questions) == 456
    return base, addresses, cues[:72], pictures, questions[:72], cache, old


def reusable(records, digest):
    for name, call in records.items():
        if call["source"] == digest:
            return name
    return None


def collect(f, app, lib, out, addresses, cues, pictures, questions, cache):
    assert pictures == [p for book in lib.volumes for p in book.identities]
    with ZipFile(f, "w") as z:
        for i, address in enumerate(addresses):
            old = cache[i]["physical"]
            logical = {}
            sent = {}
            for arm, offset in zip(v.MODES, address, strict=True):
                identity = pictures[offset]
                j, n = lib.directory.locate(offset)
                key = ed.ALL[j]
                logical[arm] = dict(
                    edition=key, page=n + 1, rgb=identity, offset=int(offset)
                )
                if identity in sent:
                    continue
                name = reusable(old, identity)
                if name is not None:
                    ref = old[name]
                    item = dict(reused=name)
                else:
                    stem = f"{i}/{key}"
                    ref = desk.emit(app, lib.volumes[j], cues[i], n + 1, stem, z, False)
                    item = dict(issued=ref, stem=f"{stem}/{n+1}/")
                assert (
                    ref["source"] == identity
                    and ref["record"]["question"] == questions[i]
                )
                sent[identity] = item
            out.append(dict(i=i, logical=logical, sent=sent, question=questions[i]))
            if i % 8 == 7:
                print(
                    i + 1,
                    "questions",
                    sum(sum("issued" in a for a in o["sent"].values()) for o in out),
                    "new calls",
                    flush=True,
                )


def main(pin, previous):
    t, bound = v.begin(
        STAGE,
        v.R / "write.py",
        v.R / "order.py",
        v.R / "native.py",
        v.path(order.STAGE),
        v.path("vectors"),
        b.R / "book_result.py",
        b.R / "desk.py",
        b.R / "write.py",
        b.R / "whole.py",
        b.path("books"),
        b.path("book-write"),
        b.path("questions"),
        b.path("editions"),
        "research/reading_glance/seal.py",
        b.S / "library.py",
        b.S / "volume_store.py",
        b.S / "session.py",
        b.S / "companion.py",
        b.S / "alignment.py",
        b.S / "glance.py",
        *package.contract(),
        "equisymbol/language.py",
        "equisymbol/reading_recipes.py",
        "equisymbol/visual_dialogue/surface.py",
        "equisymbol/visual_dialogue/sightline.py",
        "equisymbol/visual_dialogue/reading_field.py",
        gpu=True,
    )
    base, addresses, cues, pictures, questions, cache, old = inputs(pin, previous)
    assert not torch.cuda.is_initialized()
    torch.set_float32_matmul_precision("highest")
    before = s.energy()
    start = perf_counter()
    out = []
    with session.open_reader(writer=True, pin=base["reader"]) as app:
        info = app.about
        assert info["writer"] == old["writer"] and info["eye"] == old["system"]
        loaded = perf_counter()
        lib = native.restored(app.eye, base)
        warmed = perf_counter()
        ink = c.install(
            v.W / CONTACT,
            lambda f: collect(
                f, app, lib, out, addresses, cues, pictures, questions, cache
            ),
        )
        measured = s.measure(before)
    files = {CONTACT: ink, REQUESTS: c.rows(v.W / REQUESTS, out)}
    distinct = [call for row in out for call in row["sent"].values()]
    issued = [x["issued"] for x in distinct if "issued" in x]
    assert len(out) == 72 and list(v.rows(dict(files=files), REQUESTS)) == c.orjson.loads(c.orjson.dumps(out))
    v.publish(
        STAGE,
        t,
        bound,
        order=pin,
        previous=previous,
        files=files,
        measure=measured,
        load_s=loaded - start,
        restore_s=warmed - loaded,
        logical=72 * len(v.MODES),
        distinct=len(distinct),
        issued=len(issued),
        reused=len(distinct) - len(issued),
        new_time=v.timing(issued) if issued else None,
        writer=info["writer"],
        eye=info["eye"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
