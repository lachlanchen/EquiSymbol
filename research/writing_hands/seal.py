"""Check sources, control interventions, transitions and actual output glyphs before joining labels."""

from zipfile import ZipFile
import sys
from research.stream_camera import seal as cc
from . import emit as p, sheets, study as s
from .study import c


def main(pin):
    release = s.read("read", pin)
    t, b = s.begin(
        "seal",
        *p.bindings(release["training"], release["sheets"]),
        s.R / "seal.py",
        cc.s.R / "seal.py",
        c.check(s.path("read"), pin),
    )
    docs = p.e.records(s.ROSTER)
    table = sheets.read(s.read("sheets", release["sheets"]), docs, rebuild=True)
    with ZipFile(s.file(release, p.ZIP)) as z:
        auditor = cc.Packets(z)
        bank = cc.bank()
        for ((name, change, idx), request), record in zip(
            p.schedule(docs, table), s.rows(release, p.LOG), strict=True
        ):
            assert (record["method"], record["displaced"], record["read"]) == (
                name,
                change,
                idx,
            )
            auditor.run(request, record, bank)
        assert (
            len(z.infolist()) == release["blobs"] == len(auditor.keys)
            and set(z.namelist()) == auditor.keys
        )
        counts = auditor.n
    assert (
        counts["sessions"] == p.TOTAL
        and counts["complete"] + counts["unavailable"] == p.TOTAL * 2
    )
    assert (
        counts["answered_pixels"] == 2 * counts["complete"]
        and counts["complete"] == counts["learned"] + counts["quoted"]
    )
    assert all(counts[k] == v for k, v in release["traffic"].items())
    s.finish("seal", t, b, read=pin, counts=counts, verified=True)


if __name__ == "__main__":
    main(sys.argv[1])
