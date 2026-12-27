"""Rebuild every returned sequence from its exact input raster before assessment."""

from collections import Counter
import sys
import zipfile
from research.ink_span import panels, read as old
from research.ink_span.seal import recover
from . import read, study as w
from .study import s, c


def closure(stamp):
    vision = w.read("vision", stamp)
    data = s.load("panels", vision["roster"])
    assert vision["n"] == 6600 and data["documents"] == 275
    c.check(read.LEDGER, vision["ledger"])
    c.check(read.OUTPUT, vision["pictures"])
    c.check(panels.PHOTOS, data["archive"])
    c.check(panels.ORDER, data["record"])
    return data, vision


def main(stamp):
    t, b = w.begin(
        "closed",
        w.path("vision"),
        w.R / "seal.py",
        w.R / "read.py",
        s.R / "read.py",
        s.R / "panels.py",
        s.R / "seal.py",
        "equisymbol/visual_dialogue/reading.py",
        "equisymbol/visual_dialogue/print_run.py",
        "radial/stream_folio.py",
    )
    data, vision = closure(stamp)
    marks = Counter()
    natural = Counter()
    ledger = iter(c.consume(read.LEDGER, vision["ledger"]))
    pages = panels.sheets(data)
    expected = set()
    with zipfile.ZipFile(read.OUTPUT) as answers, zipfile.ZipFile(panels.PHOTOS) as src:
        for arm in read.ARMS:
            for field in old.sequence(pages):
                r = next(ledger)
                assert (
                    r["arm"] == arm
                    and all(r[k] == v for k, v in field.items())
                    and r["time"] > 0
                )
                ink = panels.photo(src, r["source"])
                n = recover(ink, r["reply"], answers)
                marks[arm] += n
                if n:
                    natural[arm] += 1
                    expected.update(r["reply"][k] + "." + k for k in ("eqg", "png"))
            print(arm, "verified", natural[arm], marks[arm], flush=True)
        assert next(ledger, None) is None
        assert (
            len(expected) == vision["stored"] == len(answers.namelist())
            and set(answers.namelist()) == expected
        )

    w.emit(
        "closed",
        t,
        b,
        vision=stamp,
        roster=vision["roster"],
        n=vision["n"],
        natural=natural,
        marks=marks,
        packets=len(expected),
        closed=True,
        joined=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
