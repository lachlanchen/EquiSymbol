"""Check all supplied rasters, cuts, locations, returned marks and decisions."""

from collections import Counter
from zipfile import ZipFile
import sys
from research.screen_energy import seal as old
from research.stream_camera import seal as packets
from . import study as s, emit
from .study import c


def main(pin):
    t, b = s.begin(
        "seal",
        s.EYE,
        s.R / "source.py",
        s.R / "emit.py",
        s.R / "fit.py",
        s.R / "seal.py",
        s.GP / "seal.py",
        "research/stream_camera/seal.py",
        c.check(s.path("read"), pin),
    )
    report = s.read("read", pin)
    info, pixels = emit.cases(report["render"])
    events = list(s.rows(report, emit.LOG))
    seq = iter(events)
    bank = packets.bank()
    with ZipFile(s.file(report, emit.CACHE)) as z:
        check = packets.Packets(z)
        for group, calls in info.items():
            n = Counter()
            ns = 0
            for i, ref in enumerate(calls):
                r = next(seq)
                assert r["ref"] == ref and r["part"] == group and r["ns"] > 0
                n[r["reply"]["stop"]] += 1
                ns += r["ns"]
                old.line(check, r, pixels[ref["page"]], pixels[ref["question"]], bank)
                if (i + 1) % 256 == 0:
                    print(group, i + 1, flush=True)
            summary = report["sessions"][group]
            assert n == summary["stops"] and sum(n.values()) == summary["calls"]
            assert abs(ns * 1e-9 - summary["seconds"]) < 1e-7
        assert next(seq, None) is None
        assert set(z.namelist()) == check.keys and len(check.keys) == len(z.infolist())
        for a, y in zip(
            s.rows(report, emit.POLICY),
            emit.flag(events, emit.policy(report["fit"]), check),
            strict=True,
        ):
            assert a == y
    s.finish(
        "seal",
        t,
        b,
        read=pin,
        calls=len(events),
        verified=True,
        unique=len(check.keys),
        checked=check.n,
    )


if __name__ == "__main__":
    main(sys.argv[1])
