"""Reconstruct all returned marks independently of the correct answer."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from equisymbol.branches import forms
from radial.stream_folio import png
from research.ink_span import panels, read
from research.ink_span.seal import recover
from research.branch_reading.seal import verify
from . import study as u, release as rel
from .study import b, c, s


def ingest(memo, part):
    return c.consume(u.W / part, memo["files"][part])


def independent_route(page):
    y = np.where(np.asarray(page.convert("L")).min(1) < 255)[0]
    lines = np.unique(y // 32)
    separate = int(bool(len(lines))) + int(np.sum(np.diff(lines) > 1))
    assert separate <= 8
    return "panel" if separate >= 4 else "interval"


def main(pin):
    t, bound = u.begin(
        "seal",
        u.path("write"),
        u.R / "seal.py",
        u.R / "write.py",
        *rel.code(),
        s.R / "seal.py",
        b.R / "seal.py",
    )
    memo = u.read("write", pin)
    rel.check_files(memo)
    rel.endpoints(memo["mix"], memo["transfer"])
    meta, roster = rel.photos()
    assert roster == memo["option_source"]
    count = Counter()
    sums = Counter()
    receipts = []
    remaining = set()
    routes = Counter()
    statuses = Counter()
    stamp = perf_counter()
    with ZipFile(u.W / "pictures.zip") as z, ZipFile(
        c.check(panels.PHOTOS, meta["archive"])
    ) as src:

        def fetch(key, ext):
            raw = z.read(key + ext)
            assert c.digest(raw) == key
            remaining.add(key + ext)
            return raw

        for i, (origin, row) in enumerate(
            zip(
                read.sequence(panels.sheets(meta)),
                ingest(memo, "interval.gz"),
                strict=True,
            )
        ):
            assert all(origin[k] == row[k] for k in origin) and set(row["arms"]) == set(
                u.ARMS
            )
            page = panels.photo(src, origin["source"])
            assert independent_route(page) == row["route"]
            routes["interval/" + row["route"]] += 1
            for k, out in row["arms"].items():
                n = recover(page, out, z)
                statuses[k + "/interval/" + out["status"]] += 1
                if n > 0:
                    sums[k] += n
                    remaining.update(out[m] + "." + m for m in ("png", "eqg"))
                count[k + "/interval/" + ("valid" if n else "empty")] += 1
            if (i + 1) % 500 == 0:
                print("quotes", i + 1, round(perf_counter() - stamp, 2), flush=True)
        data = rel.release.questions(roster)
        turns = iter(ingest(memo, "panel.gz"))
        for i, original in enumerate(data):
            for face in (0, 1):
                row = next(turns)
                assert row["face"] == face and all(
                    row[k] == original[k] for k in ("id", "doc", "genre")
                )
                page, bands = forms.print_page(original["fields"], face)
                assert fetch(row["page"], ".png") == png(page)
                assert independent_route(page) == row["route"]
                routes["panel/" + row["route"]] += 1
                ink = {}
                for key in u.ARMS:
                    for mode in rel.CONTROLS:
                        label = key + "_" + mode
                        out = row["arms"][label]
                        ink[label] = verify(out, page, bands, fetch, "full")
                        count[
                            label + "/panel/" + ("valid" if ink[label] else "lost")
                        ] += 1
                        statuses[key + "/panel/" + mode + "/" + out["stop"]] += 1
                assert set(ink) == set(row["arms"])
                receipts.append(dict(id=row["id"], face=face, ink=ink))
            if (i + 1) % 100 == 0:
                print("options", i + 1, round(perf_counter() - stamp, 2), flush=True)
        assert next(turns, None) is None
        assert remaining == set(z.namelist()) and len(remaining) == len(z.namelist())
    assert routes == memo["routing"] and statuses == memo["status"]
    assert sum(count.values()) == memo["responses"]
    u.emit(
        "seal",
        t,
        bound,
        write=pin,
        files=len(remaining),
        marks=sums,
        counts=count,
        routing=routes,
        checked=sum(count.values()),
        joined=False,
        ink=c.rows(u.W / "ink.gz", receipts),
    )


def closure(pin):
    h = u.read("seal", pin)
    assert not h["joined"]
    raw = u.read("write", h["write"])
    rel.check_files(raw)
    c.check(u.W / "ink.gz", h["ink"])
    assert raw["responses"] == h["checked"]
    rel.endpoints(raw["mix"], raw["transfer"])
    return h, raw


if __name__ == "__main__":
    main(*sys.argv[1:])
