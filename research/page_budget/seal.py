"""Verify each visual decision in paper order, before accessing the key."""

from collections import Counter
import sys
import numpy as np

from radial.stream_folio import Folio
from equisymbol.language import Source
from equisymbol.visual_dialogue import (
    ink,
    reading,
    reading_edition,
    reading_field,
    surface,
)

from . import study as s
from .study import c


def replay(row, where):
    payload = {k: c.check(where / k, h).read_bytes() for k, h in row["files"].items()}
    assert set(payload) == {"answer.png", "answer.eqg", "decisions.eqg"}
    d = row["answer"]
    raw = reading.opaque(payload["decisions.eqg"])
    assert raw.fingerprint == d["raw"] and len(raw) == d["shapes"]
    pos = 0
    pen = surface.Surface()
    assert 1 <= len(d["feedback"]) <= 32
    for expected, (boundary, n, ties) in zip(
        d["feedback"], d["boundaries"], strict=True
    ):
        assert not pen.closed and n >= 0 and ties > 0
        atom = surface.Stroke(Folio(raw.cells[pos : pos + n]), boundary, ties)
        got = pen.book.receive(atom)
        assert got == expected
        pen.path.append(atom)
        pen.ids.append(got)
        pen.closed = got in pen.index.stops
        pos += n
    assert pos == len(raw)
    assert pen.closed or len(pen.path) == 32
    result = pen.finish()
    assert (
        result.stop == row["stop"] == d["stop"]
        and result.complete == row["complete"] == d["valid"]
    )
    assert result.text == d["text"]
    assert (
        result.displayed.payload == payload["answer.eqg"]
        and result.displayed.ink.fingerprint == d["visible"]
    )
    assert result.displayed.ink == reading.opaque(payload["answer.eqg"])
    assert reading_edition.printed(result.displayed)[0] == payload["answer.png"]
    return len(result.feedback)


def view(path, info):
    item = Source.open(path)
    assert s.fileset(item) == info["files"]
    rgb = item.image
    assert ink.visual_hash(rgb) == info["rgb"]
    return rgb


def raster(i, page):
    root = s.INPUT / str(i)
    copies = []
    grids = []
    for v, record in enumerate(page["versions"]):
        figures = {k: view(root / str(v) / k, record[k]) for k in s.VIEWS}
        copies.append(np.array(figures["raw"]))
        grids.append(
            {
                arm: list(reading_field.grid(figures[k].size, limit))
                for arm, _, k, limit in s.ARMS
            }
        )
        for k in s.VIEWS[1:]:
            size = record[k]["scale"]["new_size"]
            assert record[k]["scale"]["grid"] == grids[v][k] and size == list(
                figures[k].size
            )
    a, b = copies
    (x, y, r, u), (lx, m, q, n) = page["boxes"]
    assert (x, r, u - y) == (lx, q, n - m)
    assert np.all(a[y:u, x:r] == b[m:n, lx:q]) and np.all(a[m:n, lx:q] == b[y:u, x:r])
    changed = (a != b).any(-1)
    assert int(changed.sum()) == page["modified"] > 0
    changed[y:u, x:r] = changed[m:n, lx:q] = False
    assert not changed.any() and grids[0] == grids[1]
    qgrids = {}
    for row in page["questions"]:
        lang, item = row["language"], row["index"]
        field = Source.open(root / f"{lang}{item}")
        assert s.fileset(field) == row["files"]
        qgrids[(lang, item)] = list(reading_field.grid(field.image.size, 384))
    return grids[0], qgrids


def records(d):
    n = 0
    for i, p in enumerate(d["roster"]):
        grids, qgrids = raster(i, p)
        for v, inputs in enumerate(p["versions"]):
            for q in p["questions"]:
                lang, item = q["language"], q["index"]
                for a, w, k, limit in s.order(n):
                    yield dict(
                        id=n,
                        page=p["page"],
                        variant=v,
                        language=lang,
                        item=item,
                        arm=a,
                        writer=w,
                        budget=limit,
                        view=k,
                        reading=inputs[k]["files"],
                        question=q["files"],
                        grids=[grids[a], qgrids[(lang, item)]],
                    )
                n += 1


def main(pin):
    t = s.begin("closed")
    written = s.read("writing", pin)
    d = s.read("data", written["data"])
    bound = s.bind(s.R / "seal.py", s.path("writing"), s.path("data"))
    lengths = Counter()
    stops = Counter()
    addresses = set()
    for row, expected in zip(
        c.consume(s.TRACE, written["rows"]), records(d), strict=True
    ):
        assert all(row[k] == v for k, v in expected.items())
        i, a = row["id"], row["arm"]
        assert (i, a) not in addresses
        addresses.add((i, a))
        count = replay(row, s.OUTPUT / str(i) / a)
        lengths[a] += count
        stops[row["stop"]] += 1
    assert len(addresses) == written["answers"] == d["observations"]
    s.publish(
        "closed",
        t,
        bound,
        writing=pin,
        data=written["data"],
        rows=written["rows"],
        answers=len(addresses),
        actions=lengths,
        stops=stops,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
