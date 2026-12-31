"""Post-run font coverage and clock denominators. No model or new target comparison."""

from pathlib import Path
from collections import Counter
import sys
from fontTools.ttLib import TTFont
from . import study as s
from .study import c


def codes(path):
    with TTFont(path, fontNumber=0) as f:
        return {chr(k) for k, v in f.getBestCmap().items() if f.getGlyphID(v) > 0}


def main(pin):
    regular = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf")
    alternate = regular.with_name("DejaVuSans.ttf")
    stage = "coverage"
    t, b = s.start(
        stage,
        s.R / "coverage.py",
        regular,
        alternate,
        "research/reading_confirmation/reserve.py",
        s.path("verification"),
        s.path("panel"),
        s.path("times"),
        s.path("pictured"),
    )
    verify = s.signed("verification", pin)
    assert verify["verified"] and not verify["serving"]
    scores = s.signed("result", verify["result"])
    f = s.signed("freeze", scores["freeze"])
    d = s.signed("panel", f["panel"])
    e = s.signed("pictured", f["views"]["pictured"])
    clock = s.signed("times", f["clock"])
    assert (
        b[str(regular)]
        == "8f2c103bfa3fd5de71f1b92b18f21906b5a26871fb7e19a9a4c9af539c3cc7ab"
    )
    serif, sans = map(codes, (regular, alternate))
    excluded = set()
    absent = {}
    all_text = set()
    rows = 0
    for r, q in zip(s.rows(d, "sources.gz"), s.rows(e, "pictured.gz"), strict=True):
        assert r["i"] == q["i"] == rows
        rows += 1
        bad = False
        for k, field in (("page", "printed"), ("question", "query")):
            line = r[k]
            missing = Counter(v for v in line if v not in serif)
            assert bool(missing) == (r[field] is None)
            if missing:
                absent[c.digest(line)] = dict(
                    role=k, missing={f"U+{ord(y):04X}": n for y, n in missing.items()}
                )
                bad = True
            all_text.update(line)
        assert bad == (q["result"]["failure"] == "typeface")
        if bad:
            excluded.add(q["i"])
    assert rows == 947 and len(excluded) == e["failed"]
    timings = []
    for j in [0, 1]:
        selected = [v for v in clock["measurements"] if v["pass_no"] == j]
        ok = [v for v in selected if not excluded.intersection(v["indices"])]
        indices = {i for r in ok for i in r["indices"]}
        token = {
            mode: sum(v["total"] for v in ok if v["mode"] == mode)
            for mode in ["open", "fresh"]
        }
        assert len({r["article"] for r in ok}) * 2 == len(ok)
        assert len(ok) * 3 == len(indices) * 2
        timings.append(
            dict(
                complete_each=len(indices),
                fresh=token["fresh"],
                shared=token["open"],
                ratio=token["fresh"] / token["open"],
            )
        )
    s.finish(
        stage,
        t,
        b,
        verification=pin,
        count=rows,
        affected=len(excluded),
        missing=absent,
        absent_types=dict(serif=len(all_text - serif), sans=len(all_text - sans)),
        timings=timings,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
