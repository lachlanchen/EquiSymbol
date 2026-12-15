"""Matched request timing. Original GPU answers also included sound and prose."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from radial import form_reader as reader, form_order as order, form_ink as ink
from radial.stream_folio import Folio
from radial.stream_shelf import file_hash
from research import (
    form_catalogues as ca,
    grade_form_selector as grade,
    chronicle_requests as corpus,
    chronicle_sources as src,
)

FOLDER = Path("models/chronicle/joint")
OUTPUT = corpus.PUBLIC / "cost.json"
PRIVATE = corpus.HERE / "times.json"
MARKS = corpus.HERE / "decoding.json"


def median(a):
    return float(np.median(a))


def describe(values):
    return dict(
        n=len(values), total=sum(values), median=median(values), p95=float(np.quantile(values, 0.95))
    )


def inference(model, books, board, text):
    t = perf_counter()
    visual = ink.text_folio(text)
    stamp = perf_counter()
    answer = model.predict(board, visual)
    decide = perf_counter()
    stream = answer.return_stream(board, visual, books.images.bytes)
    frame = stream.framed()
    end = perf_counter()
    if Folio.read(frame).fingerprint != stream.fingerprint:
        raise ArithmeticError("Not lossless")
    return dict(
        s=end - t,
        render=stamp - t,
        model=decide - stamp,
        output=end - decide,
        page=answer.row,
        slot=answer.addresses,
        position=answer.position,
        cells=[g.digest for g in stream.cells],
        stop=answer.stop,
        frame=sha256(frame).hexdigest(),
        bytes=len(frame),
    )


def warmup(meta, model_pin):
    t = perf_counter()
    model = reader.Reader.load(FOLDER, model_pin, "cpu")
    m = perf_counter()
    books = ca.Books(meta)
    board = books.page(True, "serif", "original")
    elapsed = perf_counter() - m
    return model, books, board, dict(model=m - t, archives=elapsed)


def initial(pin):
    stamp = perf_counter()
    torch.set_num_threads(1)
    corpus.assert_hash(grade.RESULT, pin)
    final = src.unpack(grade.RESULT)
    corpus.assert_hash(grade.emit.FREEZE, final["freeze"])
    seal = src.unpack(grade.emit.FREEZE)
    corpus.assert_hash(corpus.RESERVE, final["source"])
    meta = src.unpack(corpus.RESERVE)
    campus = corpus.legacy_inputs()
    model, books, board, cost = warmup(meta, seal["bindings"][str(FOLDER / "fit.json")])
    r = inference(model, books, board, campus[0]["question"])
    out = dict(
        **cost,
        answer=r["s"],
        frame=r["frame"],
        bytes=r["bytes"],
        until_s=perf_counter() - stamp,
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(json.dumps(out))


def trial(records):
    # Timed on the very same logits. Converting logits to log probabilities is
    # excluded from both scalar algorithms.
    cases = [order.log_probs(grade.reading(r["joint"]["logits"]).reshape(7, 7)) for r in records]
    timing = {"shortcut": [], "enumerate": []}
    steps = 0
    for i in range(6):
        trials = []
        for name in ("shortcut", "enumerate") if i % 2 else ("enumerate", "shortcut"):
            fn = order.solve if name == "shortcut" else order.exhaustive
            t = perf_counter()
            ans = [fn(c) for c in cases]
            wall = perf_counter() - t
            trials.append([k for k, v in ans])
            if name == "shortcut":
                steps = sum(int(v) for k, v in ans)
            if i:
                timing[name].append(wall)
        assert trials[0] == trials[1]
    return dict(
        n=len(cases), early=steps, passes=timing, medians={k: median(v) for k, v in timing.items()}
    )


def archive():
    corpus.assert_hash(grade.PREVIOUS, grade.COMPARATOR)
    out = {}
    for row in grade.parse(grade.PREVIOUS):
        if row["view"] == "typed":
            trace = row["times"]["pointer"]
            out[row["id"]] = sum(trace[k] for k in ("camera", "title", "answer"))
    return out


def measure(pin):
    t = perf_counter()
    torch.set_num_threads(1)
    if not __debug__ or any(p.exists() for p in (OUTPUT, PRIVATE, MARKS)):
        raise FileExistsError("Close previous measurement first")
    corpus.assert_hash(grade.RESULT, pin)
    receipt = src.unpack(grade.RESULT)
    origin = perf_counter()
    p = subprocess.run(
        [sys.executable, "-m", "research.clock_form_selector", "cold", pin],
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    cold = dict(process_wall=perf_counter() - origin, **json.loads(p.stdout))
    seal = grade.emit.close(receipt["freeze"])
    meta = corpus.held(receipt["source"])
    model_pin = seal["bindings"][str(FOLDER / "fit.json")]
    model, books, board, cost = warmup(meta, model_pin)
    fixtures = [r for r in corpus.legacy_inputs() if r["split"] == "legacy"]
    auth = {
        r["id"]: r
        for r in grade.parse(grade.emit.OUT / "responses.jsonl.gz")
        if r["id"].startswith(("serif/original/standard-", "serif/original/change-"))
    }
    times = archive()
    assert len(auth) == len(fixtures) == len(times) == 128
    old = [times[r["original"]] for r in fixtures]
    saved = []
    drift = []
    joined = []
    for i in range(6):
        round_rows = []
        for j, v in enumerate(fixtures):
            x = inference(model, books, board, v["question"])
            y = auth["serif/original/" + v["id"]]["joint"]["legal"]
            x["parity"] = (
                x["page"] == y["page"]
                and list(x["slot"]) == y["slots"]
                and x["stop"] == y["stop"]
                and x["position"] == y["position"]
                and x["cells"] == y["cells"]
            )
            if not x["parity"]:
                drift.append([i, j])
            if i == 0:
                joined.append(x["frame"])
            else:
                assert joined[j] == x["frame"]
            x["id"] = v["id"]
            round_rows.append(x)
        print("pass", i, describe([x["s"] for x in round_rows]), len(drift), flush=True)
        if i > 0:
            saved.append(round_rows)
    assert joined[0] == cold["frame"]
    timing = [median([run[j]["s"] for run in saved]) for j in range(128)]
    stage = {
        key: describe([median([r[j][key] for r in saved]) for j in range(128)])
        for key in ("render", "model", "output")
    }
    comparison = trial([auth["serif/original/" + v["id"]] for v in fixtures])
    src.save(PRIVATE, dict(runs=saved, old=old, drift=drift))
    src.save(MARKS, comparison)
    src.save(
        OUTPUT,
        dict(
            score=pin,
            fit=model_pin,
            source=file_hash(Path(__file__)),
            earlier=grade.COMPARATOR,
            raw=file_hash(PRIVATE),
            n=128,
            cold=cold,
            restore=cost,
            stages=stage,
            old=describe(old),
            current=describe(timing),
            parity_failures=len(drift),
            same_passes=6,
            per_request_ratio=describe([a / b for a, b in zip(old, timing, strict=True)]),
            aggregate_ratio=sum(old) / sum(timing),
            decoders=comparison,
            picture_bytes=describe([r["bytes"] for r in saved[0]]),
            device="CPU-one",
            elapsed=perf_counter() - t,
            rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print("timing", file_hash(OUTPUT), comparison["medians"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cold":
        initial(sys.argv[2])
    else:
        measure(sys.argv[1])
