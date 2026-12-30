"""Verify every returned pixel and turn before reading target positions."""

import sys
from zipfile import ZipFile
import statistics

from research.stream_camera import seal as checker
from . import emit as e, study as s
from .study import c


def timecheck(doc, rows):
    timing = c.read(s.file(doc, "speed.json"))
    photos = [r for k in e.NAMES for r in [d for d in rows if d["key"] == k][:8]]
    assert timing["inputs"] == [r["media"][face] for r in photos for face in e.VIEW]
    for arm in s.ARMS:
        events = timing["measurement"][arm]
        assert len(events) == 6
        for record in events:
            assert len(record["times"]) == len(record["marks"]) == 64
            assert min(record["times"]) > 0 and sum(record["times"]) == record["wall"]
            assert record["marks"] == events[0]["marks"]
            assert [j for j, k in enumerate(record["marks"]) if not k] == record[
                "failed"
            ]
        summary = doc["projection"][arm]
        tests = events[1:]
        assert statistics.median(v["wall"] for v in tests) == summary["median"]
        assert (
            statistics.median(t for v in tests for t in v["times"])
            == summary["per_image"]
        )
        assert summary["failed"] == len(events[0]["failed"])


def main(pin):
    t, b = s.begin(
        "seal",
        s.R / "seal.py",
        s.R / "emit.py",
        checker.s.R / "seal.py",
        c.check(s.path("read"), pin),
    )
    doc = s.read("read", pin)
    assert doc["model"] == e.source.p.ROOT
    rows = e.records(doc["roster"])
    timecheck(doc, rows)
    with ZipFile(s.file(doc, e.ZIP)) as archive:
        reader = checker.Packets(archive)
        bank = checker.bank()
        for (tag, r), event in zip(e.requests(rows), s.rows(doc, e.LOG), strict=True):
            assert tag == (event["method"], event["displaced"], event["read"])
            reader.run(r, event, bank)
        assert len(archive.infolist()) == len(reader.keys) == doc["blobs"]
        assert set(archive.namelist()) == reader.keys
        totals = reader.n
    assert totals["sessions"] == 13 * len(rows)
    assert totals["complete"] + totals["unavailable"] == 2 * totals["sessions"]
    assert totals["answered_pixels"] == totals["complete"] * 2
    assert totals["learned"] + totals["quoted"] == totals["complete"]
    assert all(totals[k] == v for k, v in doc["traffic"].items())
    s.finish(
        "seal", t, b, read=pin, counts=totals, blobs=len(reader.keys), verified=True
    )
    print(totals, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
