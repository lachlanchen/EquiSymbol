"""One candidate fixed in advance. Compare with local communication, older readers and a larger generator."""

from __future__ import annotations
import gc
import os
import sys
from pathlib import Path

from research.one_field import common as c, metrics as m
from research.stream_legend import write, sha
from research.stream_exam_kit import load_rows, save_rows
from . import seal, release, scans, lines, prepare as a

OUT = a.PUBLIC / "result.json"
PAGES = a.PRIVATE / "documents/grades.gz"
LINES = a.PRIVATE / "prints/grades.gz"
CODE = tuple(
    str(Path(name).resolve().relative_to(Path.cwd()))
    for name in (
        __file__,
        seal.__file__,
        release.__file__,
        scans.__file__,
        lines.__file__,
        scans.s.__file__,
        scans.s.earlier.__file__,
        lines.sp.__file__,
        m.__file__,
        lines.sp.replay.__file__,
        lines.sp.replay.verify.__file__,
        lines.sp.replay.original.__file__,
    )
)


def resolve(scan, paragraph, native, other):
    s = scan["decision"]
    p = paragraph["decision"]
    small = native * 100 < other
    transfer = s["transfer"] and s["camera"] and p["sharing"] and small
    matched = transfer and p["matched"] and s["matched"]
    speed = scan["cost"]["hundred"] and p["hundred"]
    single = scan["cost"]["individual"] and p["individual"]
    return dict(
        page_communication=s["page_communication"],
        transfer=transfer,
        comparable=matched,
        below_one_percent=small,
        native=native,
        reference=other,
        ratio=other / native,
        matched_size=matched and small,
        matched_time=matched and speed,
        matched_individual=matched and speed and single,
    )


def main(pin):
    os.umask(0o077)
    cg, t = c.setup((OUT, PAGES, LINES), cpu=True)
    signature = seal.verified(pin)
    b = signature["bindings"]
    bundle = release.verify(b["model"])
    n = bundle["models"]["page"]["inventory"]["parameters"]
    assert n == bundle["models"]["local"]["inventory"]["parameters"]
    pages, info, control, clock = scans.grades(b)
    result = scans.result(pages, info, control, clock)
    assert all(info["models"][k]["inventory"]["parameters"] == n for k in release.ARMS)
    other = control["parameters"]["learned"]
    h = save_rows(PAGES, pages)
    assert list(load_rows(PAGES, h)) == pages
    print("whole documents", result["decision"], h, flush=True)
    del pages, info, control, clock
    gc.collect()

    paragraphs, info, control = lines.grade(b)
    assert (
        info["inventory"]["parameters"] == n and other == control["parameters"]["learned"] == 2127532032
    )
    report = lines.result(paragraphs, info, control)
    assert signature["prints"]["prior_matches"] == sum(
        y["same"]["byte"] for y in report["views"].values()
    )
    k = save_rows(LINES, paragraphs)
    assert list(load_rows(LINES, k)) == paragraphs
    decision = resolve(result, report, n, other)
    assert sha(seal.OUT) == pin
    write(
        OUT,
        dict(
            bindings=dict(freeze=pin, protocol=a.RULE, code={p: sha(p) for p in CODE}),
            bootstrap=dict(seed=scans.SEED, draws=m.DRAWS),
            files=dict(documents=h, paragraphs=k),
            documents=result,
            paragraphs=report,
            decision=decision,
            cost=c.cpu_cost(cg, t),
            complete=True,
        ),
    )
    print("complete", decision, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
