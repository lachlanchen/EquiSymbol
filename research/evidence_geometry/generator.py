"""Unadapted visual generator, with the same independent question controls as before."""

from __future__ import annotations

from collections import Counter
import sys
from time import perf_counter

import torch

from research.answer_prediction import train
from research.question_change import paths as d
from research.printed_questions import emit as primary
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows
from . import reserve as r, requests as q, release, emit
from research.context_words.confirmation import generator as earlier_gen

OUT = r.PUBLIC / "generator.json"
PATH = r.PRIVATE / "generator.jsonl.gz"
CLOCK = r.PRIVATE / "generator-clock.jsonl.gz"


def bind(plan, earlier, deployment):
    stage = d.read(emit.paths("fresh")[0], deployment)
    controls = d.read(earlier_gen.OUT, emit.history()["inputs"][1])
    assert (
        earlier == controls["bindings"]["earlier"] and plan == release.PLAN == stage["bindings"]["plan"]
    )
    assert stage["bindings"]["decision"] is not None
    assert stage["bindings"] == emit.binding(
        stage["bindings"]["models"], stage["bindings"]["decision"], stage["bindings"]["acceleration"]
    )
    assert stage["files"] == {k: sha(emit.paths("fresh")[1] / k) for k in emit.base.FILES}
    if not __debug__ or sha(q.OUT) != plan or sha(primary.OUT) != earlier:
        raise ValueError("Need the original generator completion and independent request seals")
    old = read(primary.OUT)
    b = old["bindings"]
    assert b["requests"] == q.EARLIER and old["parameters"] == controls["parameters"]
    assert {k: sha(k) for k in primary.CODE} == b["code"] == controls["bindings"]["dependencies"]
    assert old["parameters"]["sha256"] == read(q.prep.OUT)["bindings"]["files"]["model.safetensors"]
    return dict(
        plan=plan,
        deployment=deployment,
        earlier=earlier,
        code=sha(__file__),
        dependencies={k: sha(k) for k in primary.CODE},
    )


def inventory(model_file):
    # One copy of each published artifact used by AutoProcessor and the model.
    files = read(q.prep.OUT)["bindings"]["files"]
    assert model_file == files["model.safetensors"]
    root = q.prep.release.ROOT
    return dict(
        weights=(root / "model.safetensors").stat().st_size,
        configuration_and_processor=sum(
            (root / k).stat().st_size for k in files if k != "model.safetensors"
        ),
        release={k: (root / k).stat().st_size for k in files},
    )


def check(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Unverified response plan")
    data = read(OUT)
    b = data["bindings"]
    assert b == bind(b["plan"], b["earlier"], b["deployment"])
    p = data["parameters"]
    assert p == read(primary.OUT)["parameters"]
    assert data["storage"] == inventory(p["sha256"])
    answers = list(load_rows(PATH, data["answers"]))
    timings = list(load_rows(CLOCK, data["timings"]))
    requests, docs = q.inputs(b["plan"])
    proc = q.prep.processor()
    for raw, meta in zip(answers, requests, strict=True):
        assert raw == meta | dict(ns=raw["ns"], **primary.decode(proc, raw["ids"], p["stops"]))
        assert raw["ns"] > 0
    for row, (sweep, i) in zip(timings, q.sweeps(requests), strict=True):
        assert (row["sweep"], row["index"]) == (sweep, i) and row["ns"] > 0
        original = answers[i]
        assert row["verified"] == (row["difference"] is None)
        if not row["verified"]:
            changed = row["difference"]
            assert changed["ids"] != original["ids"] and changed == primary.decode(
                proc, changed["ids"], p["stops"]
            )
    assert len(docs) == 357 and len(timings) == q.expected(docs) and len(answers) == 6 * len(docs)
    return data, answers, timings


@torch.inference_mode()
def main(deployment):
    plan = release.PLAN
    earlier = d.read(earlier_gen.OUT, emit.history()["inputs"][1])["bindings"]["earlier"]
    start = perf_counter()
    train.bounds(20, True)
    if any(p.exists() for p in (PATH, CLOCK, OUT)):
        raise FileExistsError("Keep original predictions")
    b = bind(plan, earlier, deployment)
    calls, docs = q.inputs(plan)
    documents = {d["id"]: d for d in docs}
    photos = q.page_bytes(docs)
    name = q.prep.release.verified()["model.safetensors"]["sha256"]
    assert name == read(primary.OUT)["parameters"]["sha256"]
    with train.job(0.78) as owner:
        assert owner.world == 1
        device = owner.device
        before = train.energy(owner.gpus)
        now = perf_counter()
        proc = q.prep.processor()
        model, parameters = primary.restore(proc, device)
        torch.cuda.synchronize(device)
        load = perf_counter() - now
        print("restored", parameters["learned"], load, flush=True)
        assert parameters == read(primary.OUT)["parameters"]

        def call(meta, trace):
            return primary.measure(
                model,
                proc,
                device,
                parameters["stops"],
                meta,
                q.prompt(documents[meta["id"]]),
                photos.get(meta["raster"]),
                trace,
            )

        rows = []
        for j, meta in enumerate(calls, 1):
            response, ns = call(meta, True)
            rows.append(dict(**meta, **response, ns=ns))
            if j % 192 == 0:
                print("collected", j, round(perf_counter() - start, 2), flush=True)
        marked = train.energy(owner.gpus)
        timings = []
        for sweep, i in q.sweeps(calls):
            response, ns = call(calls[i], False)
            ok = all(rows[i][k] == v for k, v in response.items())
            timings.append(
                dict(index=i, sweep=sweep, ns=ns, verified=ok, difference=None if ok else response)
            )
        last = train.energy(owner.gpus)
        assert len(rows) == 6 * len(docs) and len(timings) == q.expected(docs)
        assert b == bind(plan, earlier, deployment)
        h = save_rows(PATH, rows)
        t = save_rows(CLOCK, timings)
        assert rows == list(load_rows(PATH, h)) and timings == list(load_rows(CLOCK, t))
        counts = {}
        for view in q.FORMATS:
            group = [x for x in rows if x["format"] == view]
            counts[view] = dict(
                requests=len(group),
                stops=dict(Counter(x["stop"] for x in group)),
                generated=sum(len(x["ids"]) for x in group),
                input=sum(x["pieces"] for x in group),
            )
        price = train.guard(start)
        assert price["wall_seconds"] < 7200
        write(
            OUT,
            dict(
                bindings=b,
                parameters=parameters,
                load=load,
                counts=counts,
                storage=inventory(name),
                answers=h,
                timings=t,
                energy=[before, marked, last],
                identical=sum(x["verified"] for x in timings),
                cost=price,
            ),
        )
        print("frozen", len(rows), counts, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
