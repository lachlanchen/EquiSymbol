"""Recount overlaps against the actual retained pretraining text, including the twin prints."""

from __future__ import annotations

from collections import Counter
import sys
from time import perf_counter
import numpy as np

from research import enroll_stream_parallel as inputs, screen_stream_shaped as scan
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

REPORT = inputs.PUBLIC / "exposure.json"
WITNESS = inputs.PRIVATE / "addresses.json"
HERE = "research/screen_stream_parallel.py"


def join(pin):
    origin = inputs.closed(pin)
    paths = list(load_rows(inputs.LOCAL / "screen.gz", origin["files"]["screen.gz"]))
    assert len(paths) == origin["development"]["paragraphs"] and len(dict(paths)) == len(paths)
    assert all(inputs.digest(p) == s for s, p in paths)
    roster = list(inputs.rows(origin, "development"))
    assert set(dict(paths)) == {q["passage"] for q in roster}
    return paths, roster


def main(pin):
    root = cpu()
    start = perf_counter()
    if WITNESS.exists() or REPORT.exists():
        raise ValueError("Preserve the original search")
    paths, roster = join(pin)
    info = scan.pages.authenticated(scan.ARCHIVE)
    omitted = read(scan.pages.DROPPED)
    assert info["bindings"][str(scan.pages.DROPPED)] == sha(scan.pages.DROPPED)
    codec, _ = scan.pages.lexicon()
    pools = scan.pages.reader(codec, "fit")
    table = inputs.turn()
    raw = [p for _, p in paths]
    texts = raw + [p.translate(table) for p in raw]
    n = len(texts)
    short = {k for k, p in paths if len(scan.panel.retained(p)) < scan.WIDTH}
    texts += scan.probes(codec, pools, omitted)
    screen = scan.Screen(texts)
    print("candidate windows", len(screen.address), flush=True)
    used = np.zeros(len(texts), bool)
    notes = {}
    examples = {}
    for k, group in enumerate(scan.pages.GROUPS):
        then = perf_counter()
        stats, hits = screen.run(pools, k, omitted[group])
        control = info["fit"]["groups"][group]
        assert stats["records"] == control["records"] and stats["glyphs"] == control["glyphs"]
        assert hits[n + k, 0] > 0
        examples[group] = screen.confirm(codec, pools.inputs[k], hits, texts)
        assert len(examples[group]) == int((hits[:, 0] > 0).sum())
        used |= hits[:, 0] > 0
        notes[group] = dict(
            **stats,
            probe=True,
            seconds=perf_counter() - then,
            original=int((hits[: len(paths), 0] > 0).sum()),
            alternate=int((hits[len(paths) : n, 0] > 0).sum()),
        )
        print(
            group,
            notes[group]["original"],
            notes[group]["alternate"],
            round(perf_counter() - then, 2),
            flush=True,
        )
    assert used[n:].all()
    total = {k: sum(row[k] for row in notes.values()) for k in scan.FIELDS}
    assert total["records"] == 9258002 and total["glyphs"] == 14692328578
    states = {
        name: dict(original=bool(used[j]), alternate=bool(used[j + len(paths)]), short=name in short)
        for j, (name, _) in enumerate(paths)
    }
    status = []
    for r in roster:
        d = states[r["passage"]]
        status.append(
            dict(
                uid=r["uid"],
                article=r["article"],
                **d,
                old=r["earlier_supervision"] is not None,
                screened=not any(d.values()) and r["earlier_supervision"] is None,
            )
        )
    # Also give a stricter cohort dropping every row of an exposed article.
    excluded = {e["article"] for e in status if not e["screened"]}
    for row in status:
        row["article_screened"] = row["article"] not in excluded
    counts = Counter()
    for row in status:
        counts.update(k for k, v in row.items() if v is True)
    write(WITNESS, dict(examples=examples, rows=status))
    write(
        REPORT,
        dict(
            enrollment=pin,
            archive=scan.ARCHIVE,
            code={k: sha(k) for k in [HERE, *scan.BOUND, "research/reserve_stream_shaped.py"]},
            width=scan.WIDTH,
            shape="Unicode letters, marks and numbers. Single-scalar case folding.",
            articles=len({x["article"] for x in status}),
            paragraphs=len(paths),
            requests=len(roster),
            article_screened=len({x["article"] for x in status} - excluded),
            counts=counts,
            per_group=notes,
            total=total,
            private=sha(WITNESS),
            cost=receipt(root, start),
        ),
    )
    print("checked", sha(REPORT), counts)


def status(pin, source):
    if not __debug__ or not pin or sha(REPORT) != pin:
        raise ValueError("Need the signed exposure record")
    meta = read(REPORT)
    assert meta["enrollment"] == source and all(sha(k) == v for k, v in meta["code"].items())
    assert meta["private"] == sha(WITNESS)
    return read(WITNESS)["rows"]


if __name__ == "__main__":
    main(*sys.argv[1:])
