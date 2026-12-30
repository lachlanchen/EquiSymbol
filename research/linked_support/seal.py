"""Check all supplied rasters, cuts, locations, returned marks and decisions."""

from collections import Counter
from zipfile import ZipFile
import sys
from research.screen_energy import seal as old
from research.stream_camera import seal as packets
from . import study as s, emit
from .study import c


def first_attempt(current, events):
    # These hashes precede the repeat. Count every change and retain the new observation.
    first = s.W / "before-comparison"
    hashes = {
        emit.LOG: "4ecf655f2de1b99226e203ec72d1ec7e09bd35395211da6e2384a2bd5434fc05",
        emit.POLICY: "b3c29e467053869542c5684208a61847421dd730daef14cac4b5c6f86ac09ca6",
        emit.CACHE: "4b1a2e30f592b823732d13885f37d67bef9ca98a5e5e2f081a1f8e0b0e7e56f1",
    }
    for path, pin in hashes.items():
        c.check(first / path, pin)
    cnt = Counter()
    for x, y, a, b in zip(
        c.consume(first / emit.LOG, hashes[emit.LOG]),
        events,
        c.consume(first / emit.POLICY, hashes[emit.POLICY]),
        s.rows(current, emit.POLICY),
        strict=True,
    ):
        assert (
            x["part"] == y["part"]
            and x["ref"] == y["ref"]
            and a["index"] == b["index"] == cnt["n"]
        )
        cnt["n"] += 1
        cnt["response"] += x["reply"] != y["reply"]
        cnt["flags"] += a["accepted"] != b["accepted"]
        cnt["scores"] += a["scores"] != b["scores"]
        for key in [
            "original",
            "answer",
            "page",
            "boxes",
            "probability",
            "question",
            "start",
            "end",
            "stop",
        ]:
            cnt[key] += (x["trace"] or {}).get(key) != (y["trace"] or {}).get(key)
    return dict(files=hashes, differences=cnt)


def main(pin):
    t, b = s.begin(
        "seal",
        s.EYE,
        s.R / "source.py",
        s.R / "emit.py",
        s.R / "fit.py",
        s.R / "seal.py",
        c.check(
            s.A / "recovery.md",
            "5622a98c243034564ba53e3d5aa238600da698b17d21242d773eb634a0d39812",
        ),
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
        initial=first_attempt(report, events),
        verified=True,
        unique=len(check.keys),
        checked=check.n,
    )


if __name__ == "__main__":
    main(sys.argv[1])
