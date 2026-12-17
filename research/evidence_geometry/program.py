"""Select an execution on original training pages, using no held answers."""

from __future__ import annotations
from hashlib import sha256
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

from equisymbol.focused import Focus
from equisymbol.line_packing import Packed
from research.reading_program import benchmark as timer
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.visual_phrases import focus, release as prior
from research.question_change import paths as d

from . import release, reserve as r

RULE = "069833d0d3bb27ef234f295032652db146f915790e690c2ea67f9d6114ac550d"
CODE = (*focus.FILES, "research/evidence_geometry/program.py", "equisymbol/line_packing.py")
OPTIONS = ("ordinary", "focus", "packed")
BASE = focus.base


def files(arm, attempt=""):
    if arm not in ("bound", "posterior", "forecast") or (
        attempt and (not attempt.isdigit() or len(attempt) > 3)
    ):
        raise ValueError("Unknown reader or attempt")
    name = "line-training-" + arm + ("-" + attempt if attempt else "")
    return r.PUBLIC / (name + ".json"), r.PRIVATE / (name + ".gz")


def bind(arm, pin, attempt=""):
    if not __debug__ or sha(r.PUBLIC / "line-execution.md") != RULE:
        raise ValueError("Require signed execution rule")
    if arm == "bound":
        assert pin == release.REFERENCE
        book = prior.verify(pin)
    else:
        from . import selection

        x = selection.verify(pin)
        assert arm == x["short"]
        book = release.verify(x["release"])
    return dict(
        model=arm,
        source=pin,
        attempt=attempt,
        manifest=book["models"][arm]["manifest"],
        protocol=RULE,
        code={k: sha(k) for k in CODE},
    )


def open_reader(arm, device):
    book = read(prior.OUT if arm == "bound" else release.OUT)
    return release.restore(arm, book, device, capture=True)


def build(reader, option):
    if option == "ordinary":
        return reader
    return {"focus": Focus, "packed": Packed}[option](reader)


def check(first, current):
    match, error = focus.compare(first[2], current[2])
    fields, confidence = focus.field_pair(first[0], current[0])
    agree = (
        first[1] is current[1]
        if first[1] is None or current[1] is None
        else (first[1].evidence == current[1].evidence and first[1].visual == current[1].visual)
    )
    return dict(
        same=bool(match and all(fields.values()) and agree),
        pictures=agree,
        answers=match,
        confidence=confidence,
        drift=error,
        fields=fields,
    )


def collect(models):
    cases = list(timer.stages.cases())
    assert len(cases) == len(set(k for k, _, _ in cases)) == 64
    info = {}
    expected = {}
    for k, raw, q in cases:
        reference = timer.one(models["ordinary"], raw, q)
        out = {m: timer.one(models[m], raw, q) if m != "ordinary" else reference for m in OPTIONS}
        report = {m: check(reference, x) for m, x in out.items()}
        expected[k] = {m: x[2] for m, x in out.items()}
        info[k] = dict(
            format=k[0],
            ordinal=k[1],
            page=sha256(raw).hexdigest(),
            question=sha256(q.encode()).hexdigest(),
            results=report,
            answer={m: focus.signature(v) for m, v in expected[k].items()},
            stable={m: True for m in OPTIONS},
            times=[],
        )
    for step in range(5):
        for k, raw, q in cases[:: 1 if step % 2 == 0 else -1]:
            times = {}
            # Cyclic order balances the first, middle and last request.
            start = (step + k[1]) % len(OPTIONS)
            order = OPTIONS[start:] + OPTIONS[:start]
            for m in order[:: 1 if step % 2 == 0 else -1]:
                result = timer.one(models[m], raw, q)
                same, error = focus.compare(result[2], expected[k][m])
                info[k]["stable"][m] &= same
                times[m] = result[3]["ns"]
            info[k]["times"].append(times)
    return list(info.values())


def summarize(rows):
    reports = {}
    for view in sorted({x["format"] for x in rows}):
        group = [x for x in rows if x["format"] == view]
        assert sorted(x["ordinal"] for x in group) == list(range(32))
        table = {}
        for m in OPTIONS:
            spans = np.array([[t[m] for t in x["times"]] for x in group], dtype=np.int64)
            assert spans.shape == (32, 5) and (spans > 0).all()
            values = [x["results"][m] for x in group]
            times = (spans.sum(0) / 1e9).tolist()
            table[m] = dict(
                agrees=sum(x["same"] for x in values),
                stable=sum(x["stable"][m] for x in group),
                max_score=max(x["drift"] for x in values),
                max_confidence=max((x["confidence"] or 0.0) for x in values),
                passes=times,
                median_pass=median(times),
                **timer.brief(spans.flatten().tolist()),
            )
        reports[view] = table
    assert len(reports) == 2
    assert all(x["ordinary"]["agrees"] == x["ordinary"]["stable"] == 32 for x in reports.values())
    ok = {
        m: all(
            g[m]["stable"] == g[m]["agrees"] == 32 and g[m]["median_pass"] < g["ordinary"]["median_pass"]
            for g in reports.values()
        )
        for m in OPTIONS[1:]
    }
    best = min(
        (m for m, v in ok.items() if v),
        key=lambda m: sum(x[m]["median_pass"] for x in reports.values()),
        default="ordinary",
    )
    return dict(views=reports, eligible=ok, selected=best)


def verify(arm, pin, attempt=""):
    path, local = files(arm, attempt)
    x = d.read(path, pin)
    b = x["bindings"]
    assert b == bind(arm, b["source"], attempt)
    assert x["comparison"] == summarize(list(load_rows(local, x["ledger"])))
    return x


@torch.inference_mode()
def main(arm, pin, attempt=""):
    out, local = files(arm, attempt)
    if out.exists() or local.exists():
        raise FileExistsError("Preserve prior clocks")
    start = perf_counter()
    BASE.train.bounds(20, True)
    BASE.numerical()
    b = bind(arm, pin, attempt)
    with BASE.train.job(0.78) as owner:
        assert owner.world == 1
        device = owner.device
        first = BASE.train.energy(owner.gpus)
        models = {}
        account = {}
        for m in OPTIONS:
            torch.cuda.synchronize(device)
            used = torch.cuda.memory_allocated(device)
            now = perf_counter()
            engine = open_reader(arm, device) if m == "ordinary" else build(models["ordinary"], m)
            torch.cuda.synchronize(device)
            account[m] = dict(
                seconds=perf_counter() - now,
                extra_device_bytes=torch.cuda.memory_allocated(device) - used,
                host_buffers=getattr(engine, "host_bytes", 0),
            )
            models[m] = engine
            assert engine.inventory() == models["ordinary"].inventory()
            print("ready", arm, m, account[m], flush=True)
        values = collect(models)
        digest = save_rows(local, values)
        assert list(load_rows(local, digest)) == values
        comparison = summarize(values)
        assert b == bind(arm, pin, attempt)
        price = BASE.train.guard(start)
        assert price["wall_seconds"] < 5400
        write(
            out,
            dict(
                bindings=b,
                ledger=digest,
                inventory=models["ordinary"].inventory(),
                comparison=comparison,
                preparation=account,
                routes={m: dict(model.routes) for m, model in models.items() if m != "ordinary"},
                energy=[first, BASE.train.energy(owner.gpus)],
                cost=price,
            ),
        )
    print("trial", arm, comparison["selected"], sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
