"""Reopen all returned strips and compare both frozen pointers before scoring."""

import sys
from collections import Counter
from zipfile import ZipFile
import cv2
from research.book_history import emit as earlier, directory, seal as verify
from equisymbol.document_eye import plate_index as scan
from . import study as s, emit, review
from .study import h, c


def packets(index, receipt, keys):
    pages = {r["key"]: r["data"] for r in c.consume(emit.PAGES, receipt["packets"])}
    assert set(pages) == keys and len(keys) == receipt["addresses"]
    totals = Counter()
    names = set()
    with ZipFile(c.check(emit.MEDIA, receipt["archive"])) as z:
        for k in h.BOOKS:
            with scan.opened(h.ed.book(k)) as book:
                for addr, info in pages.items():
                    volume, num = addr.split("/")
                    if volume != k:
                        continue
                    n = int(num)
                    page = scan.picture(book, n)
                    ix = index.by_id[k, n]["record"]
                    parts = {key: z.read(addr + "/" + key) for key in info["sha256"]}
                    names.update(addr + "/" + key for key in parts)
                    totals.update(verify.verify_page(parts, info, ix, page))
                    totals.update(pages=1)
                    if totals["pages"] % 50 == 0:
                        print(totals["pages"], flush=True)
        assert set(z.namelist()) == names and len(z.namelist()) == len(names)
    assert totals["pages"] == len(keys)
    return dict(totals, files=len(names))


def compare(prior, row):
    assert prior["i"] == row["ordinal"]
    for name, call in row["calls"].items():
        previous = prior["responses"][name]
        assert previous["question"] == call["question"]
        selection = previous["selections"]["both_all"].copy()
        assert selection.pop("packet", None) == call["packet"]
        assert call["match"] == selection


def main(pin):
    t, b = s.start(
        "freeze",
        s.path("emit"),
        s.R / "seal.py",
        h.R / "seal.py",
        h.path("emit"),
        h.path("directory"),
        h.S / "history.py",
        h.S / "plate_index.py",
        "radial/stream_exchange.py",
        "equisymbol/visible_reply.py",
    )
    cv2.setNumThreads(1)
    receipt = s.read("emit", pin)
    fit = s.read("fit", receipt["fit"])
    panel = s.read("panel", fit["panel"])
    old = h.read("emit", s.OLD["emit"])
    controls = iter(c.consume(h.W / earlier.LEDGER, old["files"][earlier.LEDGER]))
    sources = c.consume(review.SOURCES, panel["requests"])
    calls = c.consume(emit.FILES, receipt["ledger"])
    _, index = directory.get(s.OLD["directory"])
    count = Counter()
    packets_used = set()
    for r, q in zip(calls, sources, strict=True):
        assert (
            r["image"] == q["digest"]
            and r["ordinal"] == q["ordinal"]
            and r["panel"] == q["panel"]
        )
        if r["panel"] == "retained":
            compare(next(controls), r)
        count[r["panel"]] += 1
        d = r["count"]
        bins = fit["model"]["bins"]
        j = d["n"] // 8
        assert d["positive"] == (d["possible"] and 2 * bins[1][j] > bins[0][j])
        assert d["possible"] or r["score"] == -12
        assert r["choose"] == emit.switch(r["score"], d)
        assert set(r["calls"]) == {"single", "pair"}
        for answer in r["calls"].values():
            assert answer["question"]["rgb"] == r["image"]
            assert index.rank(answer["question"], None, "all") == answer["match"]
            x = answer["match"]["answer"]
            if x is None:
                assert answer["packet"] is None
            else:
                addr = x["edition"] + "/" + str(x["page"])
                assert addr == answer["packet"]
                packets_used.add(addr)
    assert (
        count == dict(new=panel["fresh"], retained=panel["earlier"])
        and next(controls, None) is None
    )
    assert sum(count.values()) == receipt["count"]
    physical = packets(index, receipt, packets_used)
    s.end(
        "freeze",
        t,
        b,
        emit=pin,
        fit=receipt["fit"],
        panel=fit["panel"],
        count=count,
        repeated_pointers=count["retained"] * 2,
        ledger=receipt["ledger"],
        ink=physical,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
