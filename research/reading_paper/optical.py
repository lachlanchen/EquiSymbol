"""Recover translated colour printing with no cut list or answer labels."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np

from equisymbol.reading_on import print_grid as g
from research.mark_transfer import study as h
from . import study as s
from .study import o, c

FILE = "registration.gz"


def measure(grid, blob, expected=None, boxes=None):
    picture = s.image(blob)
    t = perf_counter()
    loc = grid.locate(picture)
    ms = 1000 * (perf_counter() - t)
    report = dict(
        image=c.digest(blob),
        size=picture.size,
        location=loc.report(),
        boxes=loc.boxes,
        ms=ms,
    )
    if expected is not None:
        bits = np.asarray(picture.convert("L")) < 128
        seen = b"".join(
            np.packbits(bits[y:Y, x:X]).tobytes() for x, y, X, Y in loc.boxes
        )
        assert len(seen) == 128 * len(loc.boxes)
        assert len(expected) == 128 * len(boxes) and expected
        assert (
            b"".join(np.packbits(bits[y:Y, x:X]).tobytes() for x, y, X, Y in boxes)
            == expected
        )
        report.update(
            recovered=c.digest(seen),
            shapes=seen == expected,
            addresses=tuple(map(tuple, boxes)) == loc.boxes,
            expected=c.digest(expected),
        )
    return report


def ordinary(grid, blob):
    """On unrelated inputs count real size refusals separately from no match."""
    t = perf_counter()
    try:
        return measure(grid, blob)
    except ValueError as exc:
        if str(exc) != "Use one field of up to eight megapixels":
            raise
        picture = s.image(blob)
        if max(picture.size) <= 8192 and picture.width * picture.height <= 8000000:
            raise
        return dict(
            image=c.digest(blob),
            size=picture.size,
            location=dict(status="size_refusal"),
            boxes=[],
            ms=1000 * (perf_counter() - t),
        )


def inspect(grid, roster, written, seal, screen):
    packets = {u["display"]: u for u in o.content(seal, "packets.gz")}
    count = Counter()
    with ZipFile(o.file(seal, "ink.zip")) as z:
        for k, p, q, batch in s.paired(roster, written):
            views = {}
            for kind in ("plain", "colour"):
                views[kind] = []
                for raw in (p, q):
                    blob, cuts = s.display(raw, kind)
                    views[kind].append(measure(grid, blob, raw, cuts))
            panel = k["panel"]
            check = None
            if count[panel] < s.TAPES and batch["length"] > 0:
                packet = packets[batch["display"]]
                raw = s.release.archive(z, packet)
                assert (
                    c.digest(raw) == batch["display"]
                    and len(raw) == batch["length"] * 128
                )
                check = measure(
                    grid, z.read(packet["png"] + ".png"), raw, packet["boxes"]
                )
                count[panel] += 1
            yield dict(task="pair", key=k, batch=batch, views=views, out=check)
            if k["i"] % 64 == 0:
                print("optical", panel, k["i"], flush=True)
    assert all(count[v] == s.TAPES for v in o.PANELS)
    data, units = h.sources(screen)
    assert len(units) == 320
    with ZipFile(h.file(data, h.PHOTOS)) as z:
        for u in units:
            blob = h.previous.pixel(z, u)
            yield dict(task="screen", index=u["index"], view=ordinary(grid, blob))


def counts(views):
    return dict(
        fields=len(views),
        status=dict(Counter(x["location"]["status"] for x in views)),
        ms=sum(x["ms"] for x in views),
        median_ms=float(np.median([x["ms"] for x in views])),
        total=len(views),
        activated=sum(x["location"]["status"] == "ready" for x in views),
        matched=sum(x.get("shapes", False) for x in views),
        located=sum(x.get("addresses", False) for x in views),
    )


def summarize(rows):
    result = {}
    for panel, n in zip(o.PANELS, (571, 512), strict=True):
        a = [x for x in rows if x["task"] == "pair" and x["key"]["panel"] == panel]
        assert len(a) == n
        result[panel] = {}
        for kind in ("plain", "colour"):
            v = [x["views"][kind] for x in a]
            ok = sum(all(j["shapes"] for j in pair) for pair in v)
            ready = sum(
                all(j["location"]["status"] == "ready" for j in pair) for pair in v
            )
            exact = sum(all(j["addresses"] for j in pair) for pair in v)
            result[panel][kind] = dict(
                pairs=n,
                correct=ok,
                wrong=ready - ok,
                defer=n - ready,
                addresses=exact,
                **{
                    name: counts([pair[j] for pair in v])
                    for j, name in enumerate(s.FIELDS)
                },
            )
        result[panel]["reply"] = counts([x["out"] for x in a if x["out"] is not None])
        assert result[panel]["reply"]["fields"] == s.TAPES
    result["screen"] = counts([x["view"] for x in rows if x["task"] == "screen"])
    assert result["screen"]["fields"] == 320
    return result


def main(audit, screen):
    t, b = s.start(
        "optical",
        s.R / "optical.py",
        h.R / "study.py",
        h.path("reservation"),
        o.path("recount"),
        o.path("seal"),
        o.path("write"),
        o.path("result"),
    )
    roster, table, written, seal = s.unpack(audit)
    g.engine()
    files = {
        FILE: c.rows(s.W / FILE, inspect(g.Grid(table), roster, written, seal, screen))
    }
    rows = list(c.consume(s.W / FILE, files[FILE]))
    digest = summarize(rows)
    assert len(rows) == 1083 + 320
    s.publish("optical", t, b, audit=audit, screen=screen, files=files, summary=digest)


if __name__ == "__main__":
    main(*sys.argv[1:])
