"""Authenticate the old controls and trace each actual insert before grading."""

from collections import Counter
import sys
from zipfile import ZipFile
from research.answer_bridge import freeze as earlier
from . import study as s
from .study import c, first
from .emit import requests, pop, link


def verify(read, panel, z):
    rows = requests(panel)
    n = len(rows)
    with ZipFile(s.file(panel, pop.MEDIA)) as images:
        assert set(images.namelist()) == {
            name for x in rows for name in x["images"].values()
        }
        for name in images.namelist():
            assert c.digest(images.read(name)) == name
    readings = list(s.rows(read, link.LOG))
    assert len(readings) == n * len(link.VIEWS)
    ink = earlier.Ink(z)
    for i, item in enumerate(readings):
        row = rows[i % n]
        v = link.VIEWS[i // n]
        assert (item["view"], item["i"], item["id"]) == (v, row["i"], row["id"])
        assert set(item["rows"]) == set(link.PROBES)
        for action, group in item["rows"].items():
            assert set(group) == set(s.ARMS)
            if action in ("first", "direct"):
                assert (
                    len({(x.get("page"), x.get("prompt")) for x in group.values()}) == 1
                )
            for arm, value in group.items():
                if action in ("via", "exchanged"):
                    sender = readings[i if action == "via" else i ^ 1]["rows"]["first"][
                        arm
                    ]
                    k = earlier.bridge(value, sender.get("event"))
                    if k:
                        earlier.insert(ink, row, value, k)
                ink.reading(row, value, action, v, read["cuts"])
        if not i % 40:
            print(i, dict(ink.count), flush=True)
    total = len(readings) * len(link.PROBES) * len(s.ARMS)
    assert (
        sum(ink.count[k] for k in ("ok", "camera", "insertion", "no_bridge")) == total
    )
    ink.ink.cache_clear()
    return dict(total=total, counts=dict(ink.count))


def repeat(d, z):
    st = Counter()
    prior = first.read("read", s.CONTROL)
    bank = earlier.physical.old.Pictures(z)
    for item, old, (m, _, _) in zip(
        s.rows(d, link.OLD), first.rows(prior, link.OLD), link.panel(), strict=True
    ):
        assert all(item[k] == old[k] == v for k, v in m.items())
        st["attempts"] += 1
        assert item.get("error") == old.get("error")
        if "error" in item:
            assert "parts" not in item and "parts" not in old
            st["error"] += 1
            continue
        assert set(item["parts"]) == set(s.ARMS)
        for key in ("incoming", "separate"):
            assert item["parts"][key] == old["parts"][key]
        for event in item["parts"].values():
            kind = earlier.physical.check(event, item, bank, d["cuts"], None)
            st[kind] += 1
    assert st["attempts"] == 1656
    return dict(st)


def open_prints(pin):
    read = s.read("read", pin)
    assert read["verified"]
    for k in read["files"]:
        s.file(read, k)
    return read, s.read("panel", read["panel"])


def main(pin):
    t, b = s.begin(
        "freeze",
        s.path("read"),
        s.R / "freeze.py",
        s.R / "emit.py",
        first.R / "freeze.py",
        first.R / "emit.py",
        "research/answer_address/seal.py",
        "research/paragraph_arithmetic/seal.py",
    )
    d, p = open_prints(pin)
    with ZipFile(s.file(d, link.INK)) as z:
        assert (
            len(set(z.namelist())) == len(z.namelist()) == d["stored"]
            and z.testzip() is None
        )
        review = verify(d, p, z)
        old = repeat(d, z)
    s.finish(
        "freeze",
        t,
        b,
        read=pin,
        panel=d["panel"],
        weights=d["weights"],
        files=d["files"],
        retention=old,
        assessment=review,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
