"""Freeze original and new physical keys before the next book reader sees them."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from radial.ilm import ink
from radial.stream_folio import Folio
from research.fit_ilm_palette import (
    CACHE,
    HOME,
    MODEL,
    FIT,
    EXTRA,
    FACES,
    FONTROOT,
    render,
    authenticated,
)
from research.ilm_book_inputs import SECOND, request
from research import emit_book_point as book
from research.emit_book_point import check, read, sha, write, pack, digest

PREPARE = HOME / "preparation.json"
ROWS = CACHE / "keys.jsonl.gz"
IMAGES = CACHE / "frames.zip"
PARENTS = ("fixed", "predict")
MODES = ("raw", "nearest", "align")


def inputs(label):
    check(label in book.COHORT, "split")
    all_pages = book.plan.inputs(read(book.plan.REG)["ledger"])["pages"]
    return [p for p in all_pages if p["part"] == label]


def bind(fit, native, grade, recount):
    authenticated(fit)
    release, _ = book.emitted(native)
    p = book.HOME / "result.json"
    r = book.HOME / "recount.json"
    check(
        sha(p) == grade
        and read(p)["native"] == native
        and sha(r) == recount
        and read(r)["grade"] == grade,
        "previous study",
    )
    seen = set(read(FIT)["bindings"]["fonts"].values())
    files = {str(p.relative_to(FONTROOT)): sha(p) for p in [SECOND, *(q[0] for q in EXTRA.values())]}
    check(
        len(set(files.values())) == 3 and set(files.values()).isdisjoint(seen), "training font overlap"
    )
    detail = {arm: release["bindings"]["cards"][arm]["weights"] for arm in PARENTS}
    for arm, w in detail.items():
        check(sha(MODEL.parent.parent / (arm + ".safetensors")) == w, "reader")
    return dict(
        fit=fit,
        native=native,
        grade=grade,
        recount=recount,
        files=files,
        readers=detail,
        faces=list(FACES),
        modes=list(MODES),
        size={k: v[1] for k, v in EXTRA.items()},
        code=sha(Path(__file__)),
    )


def verified(pin):
    check(sha(PREPARE) == pin, "input seal")
    info = read(PREPARE)
    b = info["bindings"]
    check(b == bind(b["fit"], b["native"], b["grade"], b["recount"]), "input bindings")
    check(sha(ROWS) == info["rows"] and sha(IMAGES) == info["pictures"], "visual key archive")
    return info


def main(fit, native, grade, recount):
    start = book.begin()
    check(not any(p.exists() for p in (ROWS, IMAGES, PREPARE)), "preserve existing keys")
    bindings = bind(fit, native, grade, recount)
    press = book.Input("trained")
    ledger = []
    report = {}
    known = {}
    with ZipFile(IMAGES, "x") as archive:
        for label in book.COHORT:
            sources = book.roster(sha(book.PREPARE), label)
            heads = {e["id"]: e["head"] for s in sources for e in s["entries"]}
            counts = Counter()
            for page, row in zip(sources, inputs(label), strict=True):
                leaf = page["pdf_page"]
                check(
                    leaf == row["page"]
                    and [e["id"] for e in page["entries"]] == [c["id"] for c in row["cases"]],
                    "page",
                )
                ids = [c["id"] for c in row["cases"]] + [c["alternative"] for c in row["cases"]]
                prior = []
                queries = []
                with np.load(book.plan.data_path(row), allow_pickle=False) as data:
                    lengths = data["length"]
                    orig = data["query"]
                for i, (k, length) in enumerate(zip(ids, lengths, strict=True)):
                    text = heads[k]
                    original = request(press, text, label)
                    prior.append(tuple(o.fingerprint for o in original))
                    extra = [
                        Folio(tuple(render(c, p, size) for c in text)) for p, size in EXTRA.values()
                    ]
                    items = {}
                    for j, (tag, value) in enumerate(zip(FACES, original + extra, strict=True)):
                        check(len(value) == length, "single marks")
                        q = ink.key(value.cells)
                        if j < 2:
                            check(
                                np.array_equal(orig[i, j, :length], q)
                                and not np.any(orig[i, j, length:]),
                                "different features",
                            )
                        addr = value.fingerprint
                        if addr not in known:
                            payload = value.framed()
                            check(Folio.read(payload) == value, "frame")
                            archive.writestr(addr + ".png", payload)
                            known[addr] = digest(payload)
                        items[tag] = dict(ink=addr, frame=known[addr], measure=digest(q.tobytes()))
                        counts[tag + "_marks"] += int(length)
                    queries.append(
                        dict(id=k, positive=i < len(page["entries"]), length=int(length), images=items)
                    )
                check(book.commit(prior) == row["questions"], "typed and serif versions")
                ledger.append(dict(page=leaf, split=label, source=row["source"], queries=queries))
                counts["requests"] += len(queries)
                counts["pages"] += 1
                counts["images"] += len(queries) * len(FACES)
            report[label] = counts
            print(label, counts, flush=True)
    with ZipFile(IMAGES) as archive:
        check(len(archive.namelist()) == len(known), "duplicate archive member")
        for addr, pin in known.items():
            cell = archive.read(addr + ".png")
            check(digest(cell) == pin and Folio.read(cell).fingerprint == addr, "read back visual")
    pack(ROWS, ledger)
    write(
        PREPARE,
        dict(
            bindings=bindings,
            counts=report,
            rows=sha(ROWS),
            pictures=sha(IMAGES),
            distinct=len(known),
            cost=book.cost(start),
        ),
    )
    print(sha(PREPARE), len(known))


if __name__ == "__main__":
    main(*sys.argv[1:])
