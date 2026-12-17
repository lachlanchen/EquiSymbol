"""Admission on training inputs for the question-directed camera."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import numpy as np
import torch

from equisymbol.focused import Focus
from research.reading_program import benchmark as old
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write

from . import prepare as p, release, emit

OUT = p.PUBLIC / "focused-training.json"
HISTORY = p.PRIVATE / "focused-training.gz"
PLAN = "0f02b1020e0c413f9022f47516fc727f9390bab83830b6659c2117b7afcfa8db"
FILES = (
    "equisymbol/focused.py",
    "equisymbol/focused_tiles.py",
    "equisymbol/reading_program.py",
    "research/visual_phrases/focus.py",
    "research/reading_program/benchmark.py",
    "research/reading_time/stages.py",
    "research/visual_uncertainty/emit.py",
)
NAMES = ("full", "focus")
base = emit.base
TOLERANCE = 1e-5


def bind(package):
    assert __debug__ and sha(p.PUBLIC / "focused.md") == PLAN
    x = release.verify(package)
    return dict(
        protocol=PLAN,
        models=package,
        manifest=x["models"]["bound"]["manifest"],
        code={k: sha(k) for k in FILES},
    )


def signature(x):
    return sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def compare(a, b):
    keys = set(a) | set(b)
    distance = {}
    same = True
    for key in keys:
        if key == "score" and key in a and key in b:
            diff = abs(a[key] - b[key])
            distance[key] = float(diff)
            same &= diff <= TOLERANCE
        else:
            same &= key in a and key in b and a[key] == b[key]
    return same, distance.get("score", 0.0)


def field_pair(x, y):
    if x is None or y is None:
        return dict(both_absent=x is y), 0.0
    drift = float(np.max(np.abs(x.confidence - y.confidence))) if len(x) == len(y) else None
    return dict(
        boxes=np.array_equal(x.boxes, y.boxes),
        choices=np.array_equal(x.choices, y.choices),
        confidence=drift is not None and drift <= TOLERANCE,
        glyphs=x.stream() == y.stream(),
        written=x.stream(proposed=True) == y.stream(proposed=True),
    ), drift


def summarize(ledger):
    out = {}
    for v in sorted({x["view"] for x in ledger}):
        rows = [x for x in ledger if x["view"] == v]
        assert sorted(x["index"] for x in rows) == list(range(32))
        timings = {}
        for key in NAMES:
            values = np.asarray([[t[key] for t in x["times"]] for x in rows], dtype=np.int64)
            assert values.shape == (32, 5) and np.all(values > 0)
            passes = (values.sum(axis=0) / 1e9).tolist()
            timings[key] = dict(
                **old.brief(values.flatten().tolist()), passes=passes, median_seconds=median(passes)
            )
        before, after = (timings[k]["median_seconds"] for k in NAMES)
        out[v] = dict(
            cases=len(rows),
            same=sum(int(x["agreement"] and all(x["fields"].values()) and x["stable"]) for x in rows),
            complete=sum(not x["error"] for x in rows),
            max_confidence=max((x["confidence"] or 0.0 for x in rows)),
            max_score=max(x["probability"] for x in rows),
            timing=timings,
            saved=1 - after / before,
        )
    ok = len(out) == 2 and all(x["same"] == x["cases"] and x["saved"] > 0 for x in out.values())
    return dict(views=out, admitted=ok)


def measure(arms):
    pages = list(old.stages.cases())
    ledger = {}
    expected = {}
    assert len(pages) == 64
    for key, raw, question in pages:
        original, other = (old.one(arms[k], raw, question) for k in NAMES)
        a, b = original[2], other[2]
        same, drift = compare(a, b)
        fields, diff = field_pair(original[0], other[0])
        expected[key] = {"full": a, "focus": b}
        ledger[key] = dict(
            view=key[0],
            index=key[1],
            source=sha256(raw).hexdigest(),
            question=sha256(question.encode()).hexdigest(),
            fields=fields,
            confidence=diff,
            agreement=same,
            probability=drift,
            error=a["error"],
            stable=True,
            original=signature(a),
            candidate=signature(b),
            times=[],
        )
    print("warm", len(ledger), flush=True)
    for j in range(5):
        for index, (key, raw, question) in enumerate(pages[:: -1 if j % 2 else 1]):
            trial = {}
            row = ledger[key]
            for k in NAMES[:: -1 if (j + key[1]) % 2 else 1]:
                field, _, answer, clock = old.one(arms[k], raw, question)
                row["stable"] &= compare(answer, expected[key][k])[0]
                row["probability"] = max(row["probability"], compare(answer, expected[key][k])[1])
                trial[k] = clock["ns"]
            row["times"].append(trial)
    return list(ledger.values())


def verified(pin):
    if sha(OUT) != pin:
        raise ValueError("Require completed training trial")
    x = read(OUT)
    assert bind(x["bindings"]["models"]) == x["bindings"]
    history = list(load_rows(HISTORY, x["history"]))
    assert x["decision"] == summarize(history)
    return x


@torch.inference_mode()
def main(package):
    start = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    if OUT.exists() or HISTORY.exists():
        raise FileExistsError("Preserve original timing")
    b = bind(package)
    with base.train.job(0.78) as device:
        board = device.device
        assert device.world == 1
        begin = base.train.energy(device.gpus)
        t = perf_counter()
        reader = release.restore("bound", read(release.OUT), board, capture=True)
        torch.cuda.synchronize(board)
        ready = perf_counter()
        prior = torch.cuda.memory_allocated(board)
        engine = Focus(reader)
        torch.cuda.synchronize(board)
        end = perf_counter()
        extra = torch.cuda.memory_allocated(board) - prior
        assert reader.reader is engine.base.reader and engine.inventory() == reader.inventory()
        ledger = measure(dict(full=reader, focus=engine))
        h = save_rows(HISTORY, ledger)
        assert ledger == list(load_rows(HISTORY, h))
        dec = summarize(ledger)
        cost = base.train.guard(start)
        assert cost["wall_seconds"] < 5400
        write(
            OUT,
            dict(
                bindings=b,
                history=h,
                decision=dec,
                reading=reader.inventory(),
                code_bytes={f: Path(f).stat().st_size for f in FILES[:2]},
                routes=dict(engine.routes),
                load=ready - t,
                extra_load=end - ready,
                primary_device_bytes=prior,
                extra_device_bytes=extra,
                pinned_bytes=engine.host_bytes,
                energy=[begin, base.train.energy(device.gpus)],
                cost=cost,
            ),
        )
    print("trial", dec["admitted"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
