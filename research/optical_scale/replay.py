"""Matched CPU requests from original page bytes through mixed glyph packets."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import os
import sys
from time import perf_counter, perf_counter_ns
from zipfile import ZipFile
import numpy as np
import torch

from equisymbol import optical_scale, read_quote as app
from research.context_words import requests as previous
from research.visual_phrases import emit as catalog
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, read, write

OUT = Path("evidence/stream-v1/optical-scale")
RECORD = OUT / "result.json"
LEDGER = OUT / "ledger.jsonl.gz"
PAGESET = "cd544b315c84d27474d440c05607b82d3a0c1e7abe7b72e8cc850961ff856a60"
REQUESTS = "0ce05cb2bdad284912fae963fbd93461b806ba9d61e53371baab78a8a0297635"
DEMO = OUT.parent / "quote-or-silence"
SYSTEMS = ("reference", "lift")
TIMES = ("contract", "selection", "export")
STRATA = previous.r.NAMES
VIEWS = previous.r.VIEWS
SEED = 20270129
DRAWS = 10000


def bindings(protocol, proof):
    assert sha(OUT / "protocol.md") == protocol and sha(OUT / "proof.json") == proof
    f = "research/formal/OpticalScale.lean"
    assert sha(f) == read(OUT / "proof.json")["modules"][f]["source"]
    assert sha(catalog.OUT) == PAGESET and sha(previous.OUT) == REQUESTS
    b = read(catalog.OUT)["bindings"]
    assert b["plan"] == REQUESTS and sha(catalog.PAGES) == b["pages"]
    case = read(DEMO / "desk/results.json")
    assert case["reader"] == app.s.READER and case["method"] == sha(app.__file__)
    assert sha(DEMO / "desk/notice/page.png") == case["files"]["notice/page.png"]
    assert sha(DEMO / "desk-questions.json") == case["examples_sha256"]
    return dict(
        protocol=protocol,
        proof=proof,
        reader=app.s.READER,
        pages=b["pages"],
        ledger=PAGESET,
        selection=REQUESTS,
        pilot=sha(DEMO / "desk/results.json"),
        code={
            p: sha(p)
            for p in (
                "equisymbol/optical_scale.py",
                "equisymbol/read_quote.py",
                "equisymbol/geometry_system.py",
                "equisymbol/phrase_system.py",
                "equisymbol/reading_session.py",
                "equisymbol/page_flow.py",
                "equisymbol/alphabet_attention.py",
                "research/optical_scale/replay.py",
                "research/optical_scale/recount.py",
            )
        },
    )


def selection():
    requests, docs = previous.inputs(REQUESTS)
    assert len(docs) == 385 and len(requests) == 2310
    eligible = {k: [d for d in docs if d["key"] == k][:4] for k in STRATA}
    order = {d["id"]: i for block in eligible.values() for i, d in enumerate(block)}
    lookup = {d["id"]: d for d in docs}
    assert len(order) == 16
    with ZipFile(catalog.PAGES) as z:
        for r in requests:
            if r["id"] not in order or r["format"] not in VIEWS:
                continue
            k = r["key"]
            j = r["slot"]
            d = lookup[r["id"]]
            q = d["questions"][j]
            rank = order[d["id"]]
            png = z.read(r["raster"])
            assert (
                sha256(png).hexdigest() == r["raster"]
                and sha256(q.encode()).hexdigest() == r["question"]
            )
            meta = dict(
                collection=k,
                article=rank,
                slot=j,
                view=r["format"],
                page=r["raster"],
                question=r["question"],
                first=SYSTEMS[(rank + j) % 2],
            )
            yield meta, png, q


class Timed:
    def __init__(self, fun):
        self.fun = fun
        self.ns = 0
        self.outputs = []

    def __call__(self, *args):
        before = perf_counter_ns()
        outcome = self.fun(*args)
        self.ns += perf_counter_ns() - before
        self.outputs.append(outcome)
        return outcome


def one(model, op, png, question):
    tap = Timed(op)
    model.contraction = tap
    t = perf_counter_ns()
    reply = model.read(question, png)
    a = perf_counter_ns()
    details, files = app.prepare(reply)
    b = perf_counter_ns()
    assert 0 < tap.ns < a - t < b - t and len(tap.outputs) == 1
    summary, winners, mean = tap.outputs[0]
    # Rows after the first three project the distinct question classes.
    assert summary.ndim == 2 and mean.shape == (len(reply.field), 128)
    assert len(winners) == len(reply.field)
    assert details["status"] == "proposed" and len(files) == 8
    return dict(contract=tap.ns, selection=a - t, export=b - t), (
        reply,
        details,
        files,
        summary,
        winners,
        mean,
    )


def diff(x, y):
    assert (
        x.shape == y.shape
        and x.dtype == y.dtype
        and torch.isfinite(x).all()
        and torch.isfinite(y).all()
    )
    return dict(
        items=x.numel(),
        differences=int(torch.count_nonzero(x != y)),
        maximum=float((x - y).abs().max()),
    )


def compare(both):
    left, right = (both[k] for k in SYSTEMS)
    p, d, files, s, w, m = left
    q, e, others, t, u, n = right
    a = {k: v for k, v in d.items() if k != "mass"}
    b = {k: v for k, v in e.items() if k != "mass"}
    return dict(
        positions=len(p.field),
        same=dict(
            winners=torch.equal(w, u),
            display=torch.equal(s[:2], t[:2]),
            selected=np.array_equal(p.field.choices, q.field.choices),
            coordinates=np.array_equal(p.field.boxes, q.field.boxes),
            metadata=a == b,
            files=files == others,
            source=p.evidence == q.evidence,
            proposed=p.visual == q.visual,
            spelling=p.spelling() == q.spelling(),
            stop=d["status"] == e["status"],
        ),
        drift=dict(
            confidence=diff(s[2], t[2]),
            question=diff(s[3:], t[3:]),
            optical=diff(m, n),
            interval=diff(
                torch.tensor([p.probability], dtype=torch.float64),
                torch.tensor([q.probability], dtype=torch.float64),
            ),
        ),
        fingerprints={
            k: sha256(
                json.dumps(
                    v[1], ensure_ascii=False, allow_nan=False, sort_keys=True
                ).encode()
            ).hexdigest()
            for k, v in both.items()
        },
    )


def measure(model, callables, meta, png, q):
    order = SYSTEMS if meta["first"] == SYSTEMS[0] else SYSTEMS[::-1]
    values = {}
    raw = {}
    for key in order:
        values[key], raw[key] = one(model, callables[key], png, q)
    return dict(**meta, ns=values, **compare(raw))


def estimates(rows):
    matrix = np.array(
        [[[r["ns"][model][t] for t in TIMES] for model in SYSTEMS] for r in rows],
        dtype=np.int64,
    )
    totals = matrix.sum(0)
    result = dict(n=len(rows))
    for j, k in enumerate(TIMES):
        x = matrix[:, :, j]
        result[k] = dict(
            ratio=float(totals[0, j] / totals[1, j]),
            saved_s=float((totals[0, j] - totals[1, j]) * 1e-9),
            **{
                name: dict(
                    seconds=float(totals[i, j] * 1e-9),
                    median_ms=float(np.median(x[:, i]) * 1e-6),
                    p95_ms=float(np.percentile(x[:, i], 95) * 1e-6),
                )
                for i, name in enumerate(SYSTEMS)
            },
        )
    return result


def interval(rows):
    draws = np.random.Generator(np.random.PCG64(SEED))
    ns = np.zeros((DRAWS, 2, len(TIMES)), dtype=np.int64)
    for name in STRATA:
        x = np.zeros((4, 2, len(TIMES)), dtype=np.int64)
        for r in rows:
            if r["collection"] == name:
                x[r["article"]] += np.array(
                    [[r["ns"][m][t] for t in TIMES] for m in SYSTEMS]
                )
        ns += x[draws.integers(0, 4, size=(DRAWS, 4))].sum(axis=1)

    def ci(x):
        return np.percentile(x, [2.5, 97.5]).tolist()

    return {
        k: dict(
            ratio=ci(ns[:, 0, j] / ns[:, 1, j]),
            saved_s=ci((ns[:, 0, j] - ns[:, 1, j]) * 1e-9),
        )
        for j, k in enumerate(TIMES)
    }


def summary(rows):
    assert (
        len(rows) == 64
        and len({(r["collection"], r["article"], r["slot"], r["view"]) for r in rows})
        == 64
    )
    order = Counter((r["collection"], r["view"], r["first"]) for r in rows)
    assert len(order) == 16 and set(order.values()) == {4}
    intervals = interval(rows)
    good = {k: sum(r["same"][k] for r in rows) for k in rows[0]["same"]}
    drift = {
        k: dict(
            items=sum(r["drift"][k]["items"] for r in rows),
            differences=sum(r["drift"][k]["differences"] for r in rows),
            maximum=max(r["drift"][k]["maximum"] for r in rows),
        )
        for k in rows[0]["drift"]
    }
    speed = all(intervals[k]["saved_s"][0] > 0 for k in TIMES[1:])
    same = all(x == len(rows) for x in good.values()) and all(
        r["maximum"] <= 1e-6 for r in drift.values()
    )
    return dict(
        changed_fingerprints=sum(
            len(set(r["fingerprints"].values())) > 1 for r in rows
        ),
        positions=sum(r["positions"] for r in rows),
        matches=good,
        drift=drift,
        timings=estimates(rows),
        intervals=intervals,
        by_study={
            k + "/" + v: estimates(
                [r for r in rows if r["collection"] == k and r["view"] == v]
            )
            for k in STRATA
            for v in VIEWS
        },
        decision=dict(equivalent=same, faster=speed, passed=same and speed),
    )


@torch.inference_mode()
def main(protocol, proof):
    start = perf_counter()
    root = cpu()
    if not __debug__ or RECORD.exists() or LEDGER.exists():
        raise ValueError("Use one fresh checked measurement")
    b = bindings(protocol, proof)
    t = perf_counter()
    model = app.s.System.load(app.s.DEEP, app.s.READER, capture=False, device="cpu")
    loaded = perf_counter()
    standard = optical_scale.install(model)
    expanded = model.contraction
    options = {"reference": standard, "lift": expanded}
    size = dict(
        entries=model.inventory()["parameters"],
        dtype=str(model.values.dtype),
        grid=True,
        columns=list(model.values.shape),
        max_value=model.values.abs().max().item(),
        restore_s=loaded - t,
        install_s=perf_counter() - loaded,
    )
    page = (DEMO / "desk/notice/page.png").read_bytes()
    q = read(DEMO / "desk-questions.json")[0]["items"][0]["question"]
    warm = measure(model, options, dict(first=SYSTEMS[0]), page, q)
    rows = []
    for meta, png, item in selection():
        rows.append(measure(model, options, meta, png, item))
        if len(rows) % 8 == 0:
            print(
                "paired",
                len(rows),
                "wall_s",
                round(perf_counter() - start, 2),
                flush=True,
            )
    model.contraction = standard
    report = summary(rows)
    pin = save_rows(LEDGER, rows)
    device = next(
        k.split(":", 1)[1].strip()
        for k in Path("/proc/cpuinfo").read_text().splitlines()
        if k.startswith("model name")
    )
    data = dict(
        bindings=b,
        machine=device,
        cpu=sorted(os.sched_getaffinity(0)),
        torch=torch.__version__,
        matrix=torch.get_float32_matmul_precision(),
        threads=torch.get_num_threads(),
        reader=size,
        notice=warm,
        unit="article",
        strata=list(STRATA),
        seed=SEED,
        replicates=DRAWS,
        ledger=pin,
        **report,
        resource=receipt(root, start),
    )
    write(RECORD, data)
    print("result", sha(RECORD), data["decision"], data["resource"]["seconds"])


if __name__ == "__main__":
    main(*sys.argv[1:])
