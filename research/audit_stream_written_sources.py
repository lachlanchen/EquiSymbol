"""Authenticate visible inputs to every writer run, before restoring weights."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
import sys

from research import stream_written_cases as plans
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from radial.stream_written_log import original

TRANSFER = "27b3d850f27efe77f7365653931e647428a3e9c3f7b13468434fa43b9b042a9f"
DOCUMENT = plans.PUBLIC / "sources.json"
SOURCE = plans.FOLDER / "sources.jsonl.gz"
BIND = (
    "research/audit_stream_written_sources.py",
    "research/stream_written_cases.py",
    "radial/stream_written_log.py",
    "radial/write_glyphs.py",
    "radial/stream_written_page.py",
    "radial/stream_folio.py",
    "radial/stream_exchange.py",
)


def bindings(pin):
    if (
        not __debug__
        or pin != TRANSFER
        or sha(plans.POLICY) != plans.RULE
        or sha(plans.books.SOURCE) != plans.transfer.SHEETS
    ):
        raise ValueError("External signatures required")
    plans.transfer.requests(pin)
    return dict(
        transfer=pin,
        roster=plans.EXAMS,
        protocol=plans.RULE,
        illustrations=plans.transfer.SHEETS,
        code={p: sha(p) for p in BIND},
    )


def identify(name, q):
    return dict(
        suite=name,
        uid=q.uid,
        positions=q.length,
        limit=q.limit,
        input=original(q.page) if q.page is not None else None,
    )


def load(pin):
    if not __debug__ or sha(DOCUMENT) != pin:
        raise ValueError("Missing original input census")
    report = read(DOCUMENT)
    if report["bindings"] != bindings(TRANSFER):
        raise ValueError("Changed input material")
    result = {k: [] for k in plans.SUITES}
    for row in load_rows(SOURCE, report["inputs"]):
        result[row["suite"]].append(row)
    for k, v in result.items():
        if len(v) != report["totals"][k]["rows"] or len({x["uid"] for x in v}) != len(v):
            raise ValueError("Repeated or missing question")
    return result


def verify(suite, plans, registry):
    for i, (q, r) in enumerate(zip(plans, registry[suite], strict=True)):
        if identify(suite, q) != r:
            raise ValueError(f"Wrong input at {suite}/{i}")
        yield q


def main(pin):
    start = perf_counter()
    root = cpu()
    bind = bindings(pin)
    if DOCUMENT.exists() or SOURCE.exists():
        raise FileExistsError(DOCUMENT)
    source = plans.Sources()
    expected = dict(
        exam=6976,
        questions=2048,
        illustrated=3072,
        search=1024,
        transfer=12 * len(read(plans.transfer.STUDY)["cases"]),
    )
    full = []
    summary = {}
    for suite in plans.SUITES:
        before = perf_counter()
        rows = []
        hist = Counter()
        for q in source.cases(suite, pin):
            rows.append(identify(suite, q))
            hist[q.limit] += 1
        assert len(rows) == len({q["uid"] for q in rows}) == expected[suite]
        summary[suite] = dict(
            rows=len(rows),
            maximum=max(x["positions"] for x in rows),
            positions=sum(x["positions"] for x in rows),
            caps={str(i): n for i, n in hist.items()},
            overflow=sum(x["input"] is None for x in rows),
            distinct=len({x["input"] for x in rows}),
            seconds=perf_counter() - before,
        )
        print(suite, summary[suite], flush=True)
        full.extend(rows)
    report = dict(
        bindings=bind, totals=summary, inputs=save_rows(SOURCE, full), cost=receipt(root, start)
    )
    assert not report["cost"]["swap_bytes"] and report["cost"]["seconds"] < 5400
    write(DOCUMENT, report)
    release = sha(DOCUMENT)
    assert sum(map(len, load(release).values())) == len(full)
    print("Source sweep", release, len(full), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
