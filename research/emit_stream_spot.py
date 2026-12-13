"""Seal all autonomous title choices and paired pictorial replies before scoring."""

from __future__ import annotations
import os
import sys
import time
import torch
from radial.stream_indication import Reader, restore
from radial.stream_illustrated_writer import Illustrator
from radial.stream_unified import Model
from research.stream_spot_panel import PUB, HOME, ROWS, OLD, AUTH, VIEWS, sealed
from research.stream_illustrated_panel import inputs
from research.train_stream_spot import valid, CHOICE, INPUTS
from research.emit_stream_illustrated import capture, intake, wire, settings, DEPLOY, store
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_history_pairs import h

BASE = "731e0e21ccaf0ccb2af08dc2229649c5fc803c1b70058784c5fe3d49798bf390"
FREEZE = PUB / "freeze.json"
ARMS = ("spell", *INPUTS)
CODES = (
    "research/emit_stream_spot.py",
    "research/train_stream_spot.py",
    "radial/stream_indication.py",
    "radial/stream_spot.py",
    "research/stream_spot_panel.py",
)


def bind(panel, fit):
    s = sealed(panel)
    if sha(CHOICE) != fit:
        raise ValueError("Changed model choice")
    a = read(CHOICE)
    runs = {k: valid(k, a["fits"][k]) for k in INPUTS}
    assert a["selected"] == min(INPUTS, key=lambda k: runs[k]["nats"])
    return dict(
        legacy=settings(OLD, AUTH, BASE),
        panel=panel,
        cohort=s["counts"],
        choice=fit,
        selected=a["selected"],
        source={k: sha(k) for k in CODES},
    )


def cases(panel):
    s = sealed(panel)
    sources = inputs(OLD, "reserve")
    result = []
    for row, m, image in zip(read(ROWS), s["cases"], sources, strict=True):
        i = m["ordinal"]
        assert row["id"] == m["id"] == image["id"] and image["rgba"] == m["source"]
        for mode in VIEWS:
            sentence = row["questions"][mode]
            assert m["questions"][mode] == h(sentence)
            tag = dict(
                ordinal=i,
                group=m["english_group" if mode == "english" else "group"],
                route=mode,
                view="drawing" if mode == "drawing" else "direct",
            )
            # Give the model only the anonymous original and the question.
            request = (
                {k: image[k] for k in ("image", "source_sha", "rgba")} | {"question": sentence}
                if mode == "drawing"
                else dict(sentence=sentence)
            )
            result.append((tag, request))
    assert len(result) == 640
    return result


def location(i):
    assert 0 <= i < 640
    x = HOME / "replies" / f"{i:04}.jsonl.gz"
    return x, x.with_suffix(".seal")


def render(agent, tag, req, models):
    begin = time.perf_counter()
    query = intake(agent, tag, req)
    source = capture(query)
    camera = time.perf_counter() - begin
    streams = [wire(agent.joint, query.query.folio)]
    if query.question:
        streams.append(wire(agent.joint, query.seen.folio))
    results = {}
    cache = {}
    for name, model in models.items():
        t = time.perf_counter()
        visit = model.consult(query)
        gap = time.perf_counter() - t
        page = visit.page
        key = page.head if page else None
        dst = dict(
            time=gap,
            call=visit.title.trace(True),
            title=wire(agent.joint, visit.title.result.visual),
            literal=visit.literal,
            found=key,
            entry=h(page.text()) if page else None,
        )
        if tag["route"] in ("drawing", "direct"):
            if key in cache:
                dst.update(reuse=cache[key])
            else:
                start = time.perf_counter()
                picked = model.write(query, visit)
                spent = time.perf_counter() - start
                output = store(agent, picked)
                log = output.pop("trace")
                assert log["call"] == dst["call"] and output.pop("title") == dst["title"]
                dst.update(
                    reply={**output, **{k: log[k] for k in ("illustrations", "answer")}}, seconds=spent
                )
                cache[key] = name
        results[name] = dst
    return dict(tag=tag, camera=camera, source=source, streams=streams, results=results)


def load(i, plan, tag):
    path, r = location(i)
    src = read(r)
    if not src["run"] or src["settings"] != plan or src["tag"] != tag or sha(path) != src["rows"]:
        raise ValueError("Incomplete release")
    (v,) = load_rows(path, src["rows"])
    assert v["tag"] == tag and tuple(v["results"]) == ARMS
    return v


def run(panel, fit):
    assert __debug__ and not FREEZE.exists()
    start = time.perf_counter()
    params = bind(panel, fit)
    contract = h(str(sorted(params.items())))
    requests = cases(panel)
    owner = os.environ["INVOCATION_ID"]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with job(0.77) as gpu:
        assert gpu.world == 1
        a, card = Model.load(DEPLOY, device=gpu.device, expected=params["legacy"]["parent"]["card"])
        logs = []
        try:
            primary = Illustrator.attach(a, card, AUTH)
            models = dict(spell=primary)
            for k in INPUTS:
                models[k] = Reader(primary, restore(fit, device=gpu.device, mode=k))
            for i, (tag, r) in enumerate(requests):
                path, s = location(i)
                if not s.exists():
                    entry = render(a, tag, r, models)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write(s, dict(settings=contract, tag=tag, rows=save_rows(path, [entry]), run=owner))
                load(i, contract, tag)
                logs.append(sha(s))
                if i < 2 or (i + 1) % 40 == 0:
                    print(i + 1, round(time.perf_counter() - start, 2), flush=True)
        finally:
            a.close()
        bill = resources(start)
        assert not bill["swap"] and bill["allocated"] <= 19 * 2**30 and params == bind(panel, fit)
        write(FREEZE, dict(settings=params, contract=contract, logs=logs, owner=owner, cost=bill))
        print("sealed", sha(FREEZE), bill, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
