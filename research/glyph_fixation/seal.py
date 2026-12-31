"""Reopen both original scan books. Check exact dense winners and answer bytes."""

from collections import Counter
import sys
from zipfile import ZipFile
import numpy as np
from equisymbol.document_eye import plate_index as scan
from research.book_history import seal, directory, emit as old
from . import study as s, emit
from .study import c, h


def main(pin):
    t, b = s.start(
        "freeze",
        s.file("emit"),
        s.R / "seal.py",
        s.R / "emit.py",
        h.R / "seal.py",
        h.R / "directory.py",
        h.S / "plate_index.py",
        "radial/stream_routing.py",
        h.V / "print_run.py",
    )
    rec = s.read("emit", pin)
    d, index = directory.get(s.PRIOR["directory"])
    rows = list(c.consume(s.ROWS, rec["records"]))
    catalog = {u["address"]: u["record"] for u in c.consume(s.PACKETS, rec["packets"])}
    queries = emit.questions()
    assert len(rows) == rec["calls"] == 2 * len(queries)
    symbols = set()
    need = set()
    for j, x in enumerate(rows):
        assert x["name"] == s.NEW[j // len(queries)] and x["i"] == j % len(queries)
        q = queries[x["i"]]
        assert x["question"]["rgb"] == old.m.ink.visual_hash(
            old.m.picture(old.value(q))
        )
        symbols.update(x["question"]["weights"])
        for choice in x["selections"].values():
            if "packet" in choice:
                need.add(choice["packet"])
    assert need == set(catalog) and len(catalog) == rec["count"]
    dense = np.load(h.file(d, directory.SCORES), mmap_mode="r", allow_pickle=False)
    assert dense.shape[1] == 2 and dense.dtype == np.float64
    audit = Counter()
    for k, mode in enumerate(old.MODES):
        matrix = seal.exact_data(index, dense[:, k, :], mode, symbols)
        for x in rows:
            audit.update(
                seal.exact_rank(
                    index.layers[mode],
                    matrix,
                    x["question"],
                    x["selections"],
                    queries[x["i"]]["edition"],
                    mode,
                )
            )
    assert audit["results"] == 4 * len(rows)
    physical = Counter()
    members = set()
    with ZipFile(c.check(s.MEDIA, rec["streams"])) as images:
        for edition in h.BOOKS:
            with scan.opened(h.ed.book(edition)) as doc:
                for name, packet in catalog.items():
                    book, n = name.split("/")
                    if book != edition:
                        continue
                    addr = (book, int(n))
                    raw = {
                        key: images.read(name + "/" + key) for key in packet["sha256"]
                    }
                    members.update(name + "/" + key for key in raw)
                    physical.update(
                        seal.verify_page(
                            raw,
                            packet,
                            index.by_id[addr]["record"],
                            scan.picture(doc, int(n)),
                        )
                    )
                    physical["pages"] += 1
        assert members == set(images.namelist()) and len(images.namelist()) == len(
            members
        )
    assert physical["pages"] == len(catalog)
    s.end(
        "freeze",
        t,
        b,
        verified=True,
        emit=pin,
        fit=rec["fit"],
        checks=dict(audit),
        physical=dict(physical),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
