"""Replay both pixel planes of each answer before joining any targets."""

from collections import Counter
import math
import sys
from zipfile import ZipFile
from research.marked_paragraphs import capture
from research.mixed_quotes import study as original, read
from equisymbol.reading_marks import field
from . import emit, study as s
from .study import c


def check(tape, question, choice, z):
    if not tape or not question:
        assert choice == dict(status="unavailable")
        return 0
    if len(tape) + len(question) > field.LIMIT:
        assert choice == dict(status="overlength")
        return 0
    assert choice["status"] == "answered"
    cut = choice["interval"]
    left, right = cut["start"], cut["stop"]
    assert 0 <= left < right <= len(tape) and right - left <= field.INTERVAL
    strip = capture.get(z, choice["packet"])
    assert len(strip) == right - left
    for plane in ("reading", "original"):
        x = getattr(tape, plane).cells[left:right]
        y = getattr(strip, plane).cells
        assert len(x) == len(y)
        for a, b in zip(x, y, strict=True):
            assert (a.width, a.height, a.rgba) == (b.width, b.height, b.rgba)
    assert field.spell(strip) == choice["text"]
    assert math.isfinite(choice["log_mass"]) and choice["log_mass"] <= 1.0e-5
    assert (
        choice["margin"] is None
        if len(tape) == 1
        else math.isfinite(choice["margin"]) and choice["margin"] >= 0
    )
    return len(strip)


def main(pin):
    t, b = s.begin(
        "reopen", *emit.CODE, s.R / "reopen.py", c.check(s.path("emit"), pin)
    )
    output = s.read("emit", pin)
    camera = original.read("read", s.PRINTS)
    assert output["source"] == s.PRINTS
    rows = list(s.rows(output, emit.LOG))
    originals = list(original.rows(camera, read.DATA))
    assert len(rows) == output["questions"] == 1352 and len(originals) == 676
    counts = {k: Counter() for k in s.LABELS}
    seen = set()
    with ZipFile(s.file(output, emit.INK)) as z, ZipFile(
        original.file(camera, read.PAGES)
    ) as images:
        for i, item in enumerate(originals):
            tape = capture.get(images, item["page"]) if item.get("page") else None
            for j, address in enumerate(item["questions"]):
                trial = rows[2 * i + j]
                assert (
                    trial["source"] == item.get("page")
                    and trial["photo"] == item["photo"]
                    and trial["i"] == i
                )
                assert (
                    trial["question"] == address
                    and trial["j"] == j
                    and set(trial["arms"]) == set(s.LABELS)
                )
                q = capture.get(images, address) if address else None
                assert trial["width"] == (len(tape) + len(q) if tape and q else None)
                for k, r in trial["arms"].items():
                    marks = check(tape, q, r, z)
                    counts[k][r["status"]] += 1
                    if marks:
                        counts[k]["glyphs"] += marks
                        counts[k]["verified"] += 1
                        seen.add(r["packet"] + ".eqr")
        assert len(seen) == len(z.namelist()) and seen == set(z.namelist())
    for k, a in counts.items():
        assert a["verified"] == output["conditions"][k].get("answered", 0)
        assert sum(a[i] for i in ("answered", "overlength", "unavailable")) == len(rows)
    print(counts, flush=True)
    s.finish(
        "reopen",
        t,
        b,
        emit=pin,
        source=s.PRINTS,
        counts=counts,
        distinct=len(seen),
        requests=output["calls"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
