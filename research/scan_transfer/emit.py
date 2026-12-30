"""Collect the complete visual reports without reading any answer key."""

from __future__ import annotations
from time import perf_counter
import os
import sys
import torch
from equisymbol import scan_review as app
from research.page_memory import release
from research.one_field import common as cap
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.observed_pages import study as s
from research.observed_pages.study import c

A = c.BASE / "scan-transfer"
W = c.HOME / "scan-transfer"
REPORTS = W / "reports"
OUT = A / "responses.json"
LEDGER = W / "runs.jsonl.gz"
RESERVE = "2b2d5a180b403bca5bcff0d0ec975bf0b302cd4fd5146c1ed85d0fd9f7fc30a1"
PLAN = "90d73c07516348987ba7c2bf8224bff81497a5058ad529258b154fea9df18897"
LIMIT = 6 << 30


def addresses():
    # The enrolled image list predates later versions of the HTTP client.
    # Only the original immutable roster and raw inputs enter this separate reader.
    prep = c.read(s.path("reserve"), RESERVE)
    cases, q = s.inputs(prep)
    assert len(cases) == len(q) == 160
    return cases, q


def request(cases):
    seen = set()
    for r in s.plan(cases):
        k = r["index"], r["side"]
        if k not in seen:
            seen.add(k)
            yield {j: v for j, v in r.items() if j not in ("serial", "mode")}


def binding(pin):
    if not __debug__ or c.sha(A / "protocol.md") != PLAN:
        raise ValueError("Protocol mismatch")
    doc = release.verify(pin)
    page = doc["models"]["page"]
    assert page["inventory"]["parameters"] == 19291863
    return dict(
        protocol=PLAN,
        release=pin,
        model=page["sha256"],
        reserve=RESERVE,
        files=c.pins(
            [
                "research/scan_transfer/emit.py",
                "equisymbol/scan_review.py",
                "equisymbol/field.py",
                s.path("reserve"),
                "research/observed_pages/study.py",
                "equisymbol/whole_page.py",
                "equisymbol/scan.py",
                "equisymbol/scan_plane.py",
            ]
        ),
    )


def usage(folder):
    items = list(folder.iterdir())
    if not all(p.is_file() and not p.is_symlink() for p in items):
        raise ValueError("Malformed report folder")
    return sum(p.stat().st_size for p in items)


def collect(model, b, requests, questions, run, t):
    records = []
    written = 0
    for j, r in enumerate(requests):
        q = questions[r["index"]]
        raw = s.img(r["source"])
        assert c.digest(q) == r["question"]
        out = REPORTS / str(j)
        measure = energy(run.gpus)
        start = perf_counter()
        record = app.answer(model, b["model"], raw, [q], out)
        torch.cuda.synchronize()
        wall = perf_counter() - start
        last = energy(run.gpus)
        assert record["input"] == r["source"]
        written += usage(out)
        if written > LIMIT - 128 * (1 << 20):
            raise RuntimeError("Private storage allowance exhausted")
        records.append(
            dict(
                request=r,
                ordinal=j,
                report=c.sha(out / "result.json"),
                seconds=wall,
                board=[measure, last],
            )
        )
        if (j + 1) % 32 == 0:
            print(
                "exported",
                j + 1,
                "seconds",
                round(perf_counter() - t, 2),
                "bytes",
                written,
                flush=True,
            )
            cap.device_cost(t, 2700)
    return records, written


def main(pin):
    os.umask(0o077)
    _, t = cap.setup([OUT, LEDGER, REPORTS], cpu=False)
    b = binding(pin)
    cases, questions = addresses()
    requests = list(request(cases))
    assert len(requests) == 320
    with job(0.73) as run:
        assert run.world == 1
        before = energy(run.gpus)
        m = app.Reader.load(release.header("page"), b["model"], device=run.device)
        torch.cuda.synchronize()
        ready = perf_counter() - t
        rows, size = collect(m, b, requests, questions, run, t)
        h = c.rows(LEDGER, rows)
        assert rows == list(c.consume(LEDGER, h))
        cost = cap.device_cost(t, 2700)
        assert cost["cgroup_peak"] <= 16 << 30
        print(
            "frozen",
            c.save(
                OUT,
                dict(
                    bindings=b,
                    rows=h,
                    cost=cost,
                    questions=len(cases),
                    runs=len(rows),
                    ready=ready,
                    board=[before, energy(run.gpus)],
                    bytes=size,
                    complete=True,
                ),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
