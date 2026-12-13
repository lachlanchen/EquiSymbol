"""Reuse the first title and any identical reply call, then produce all changed replies."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch

from radial.stream_dispatch import ARMS, Choice
from radial.stream_article_signal import Guided
from radial.stream_local_words import Bound
from radial.stream_codec import V
from research import train_stream_article_signal as fit, emit_stream_dispatch as old
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows

RELEASE = fit.HERE / "freeze.json"
PRIVATE = old.PRIVATE / "shelf"
ROOT = PRIVATE / "native"
BASE = "223155aee86fb6bf1b19fc41fe144fdbd99e778f5f5da19b8b046ddd6380ea98"
PACKS = old.trial.PACKS


def binding(pin):
    fit.verified(pin)
    if not __debug__ or sha(old.RELEASE) != BASE:
        raise ValueError("Expected prior consultation")
    return (
        old.bindings()
        | fit.bindings()
        | {str(k): sha(k) for k in ("research/emit_stream_article_signal.py", old.RELEASE, fit.ARTIFACT)}
    )


def plan(pack, original, sources, trace, art):
    """The update observes the count on this page. No reference or correctness flag enters."""
    queries, _, pages, base = sources
    folder = old.ROOT / pack
    choices = list(
        load_rows(folder / "choices.jsonl.gz", original["panels"][pack]["assets"]["choices.jsonl.gz"])
    )
    assert len(choices) == len(queries)
    _, extra, answers, more = trace
    visible = pages + more
    rows = []
    for j, (req, prior) in enumerate(zip(base + extra, answers, strict=True)):
        page = visible[req["article"]]
        i = req["index"]
        raw = choices[i]
        initial = Choice(
            raw["selected"], tuple(raw["probabilities"][name] for name in ARMS), raw["source"]
        )
        count = sum(a >= V for a in req["prompt"])
        assert len(page["bank"]) <= count and (page["record"] is not None or count == 0)
        seen = count if page["record"] is not None else None
        new = art.update(initial, seen)
        assert prior["route"] == initial.arm and j == prior["id"] and i == raw["index"]
        rows.append(
            dict(id=j, index=i, initial=initial.arm, count=seen, page=page["sha"], **new.report())
        )
    return rows


def compare(trace, rows, complete):
    counts = Counter()
    for old_r, item, record in zip(trace[2], rows, complete, strict=True):
        assert (
            item["id"] == old_r["id"] == record["id"]
            and old_r["prompt"] == record["prompt"]
            and old_r["length"] == record["length"]
        )
        assert item["selected"] == record["route"] and item["initial"] == old_r["route"]
        if item["initial"] == item["selected"]:
            assert old_r == record
        counts[str(item["initial"]) + "->" + item["selected"]] += 1
    return dict(counts)


def block(engine, pack, prior, sources, trace, path):
    start = perf_counter()
    choices = plan(pack, prior, sources, trace, engine.art)
    queries, _, pages, base = sources
    _, more, answers, extra = trace
    prompts = base + more
    visible = pages + extra
    print("plan", pack, len(choices), sum(r["initial"] != r["selected"] for r in choices), flush=True)
    index, images = old.initial.collect(engine.shared.joint, pages, extra, old.ROOT / pack)
    tensor = torch.from_numpy(
        np.stack([old.initial.normalize(old.initial.luminance(g)) for g in images])
    )
    sensor = engine.shared.reader
    vectors = old.initial.features(sensor.model, tensor, sensor.views, cap=256)
    result = list(answers)
    costs = {}
    changed = 0
    for name, expert in engine.shared.members.items():
        positions = [row["id"] for row in choices if row["selected"] == name and row["initial"] != name]
        if not positions:
            continue
        requests = [prompts[j] for j in positions]
        bounds = [
            Bound(tuple(req["prompt"]), (), tuple(index[i] for i in visible[req["article"]]["bank"]))
            for req in requests
        ]
        fresh, metric = old.initial.writer.emit(
            expert, expert.joint, vectors, bounds, positions, native=True, length=256
        )
        assert len(fresh) == metric["n"] == len(positions)
        for pos, value in zip(positions, fresh, strict=True):
            assert pos == value["id"]
            result[pos] = value | dict(route=name)
        changed += len(fresh)
        costs[name] = metric
    save_rows(path / f"{pack}-answers.jsonl.gz", result)
    save_rows(path / f"{pack}-routes.jsonl.gz", choices)
    return dict(
        queries=len(queries),
        replies=len(choices),
        generated=changed,
        reused=len(answers) - changed,
        matrix=compare(trace, choices, result),
        costs=costs,
        seconds=perf_counter() - start,
    )


def verify(pin):
    if sha(RELEASE) != pin:
        raise ValueError("Supply an authenticated output receipt")
    rec = read(RELEASE)
    assert rec["bindings"] == binding(rec["fit"]) and rec["freeze"] == BASE and not rec["cost"]["swap"]
    assert {f.name: sha(f) for f in ROOT.iterdir()} == rec["assets"]
    art = fit.verified(rec["fit"])
    prior, sources, traces = old.verify(BASE)
    route = {}
    for pack in PACKS:
        rows, answers = [
            list(load_rows(ROOT / k, rec["assets"][k]))
            for k in (f"{pack}-routes.jsonl.gz", f"{pack}-answers.jsonl.gz")
        ]
        assert rows == plan(pack, prior, sources[pack], traces[pack], art)
        report = rec["panels"][pack]
        assert report["matrix"] == compare(traces[pack], rows, answers)
        assert report["generated"] == sum(r["selected"] != r["initial"] for r in rows)
        assert report["generated"] + report["reused"] == report["replies"] == len(rows)
        visits, extra, _, added = traces[pack]
        traces[pack] = (visits, extra, answers, added)
        route[pack] = rows
    return rec, sources, traces, route


@torch.inference_mode()
def main(pin):
    start = perf_counter()
    if ROOT.exists() or RELEASE.exists():
        raise FileExistsError()
    PRIVATE.mkdir(exist_ok=True)
    fixed = binding(pin)
    cv2.setNumThreads(1)
    prior, sources, traces = old.verify(BASE)
    with old.job(0.766):
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        mark = perf_counter()
        agent, card = old.Model.load(old.ASSISTANT, device="cuda", expected=old.NATIVE)
        try:
            engine = Guided.attach(agent, card, pin)
            torch.cuda.synchronize()
            load = perf_counter() - mark
            sizes = engine.shared.sizes()
            assert sizes == prior["components"]
            print("restored", round(load, 2), flush=True)
            with TemporaryDirectory(dir=PRIVATE) as tmp:
                path = Path(tmp)
                panels = {p: block(engine, p, prior, sources[p], traces[p], path) for p in PACKS}
                assert binding(pin) == fixed
                rec = dict(
                    bindings=fixed,
                    freeze=BASE,
                    fit=pin,
                    panels=panels,
                    load_s=load,
                    shared=sizes,
                    likelihood=engine.art.likelihood.size,
                    assets={f.name: sha(f) for f in sorted(path.iterdir())},
                    cost=old.initial.bound(start),
                )
                path.rename(ROOT)
            write(RELEASE, rec)
            print("terminal", sha(RELEASE), rec["cost"])
        finally:
            agent.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
