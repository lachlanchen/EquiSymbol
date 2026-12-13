"""One pass over frozen questions. Persist retrieved and returned pixels before any label join."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import os
import base64
import numpy as np
import sys
import time
import torch

from radial.stream_folio import Folio
from radial.stream_indication import locate
from research import emit_stream_question_transfer as history
from research import stream_referents as sources
from research.train_stream_deictic import ARMS, load, verify
from research.stream_foreign_features import resources
from research.stream_referent_pairs import fetch
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.stream_referents import PUB, HOME, h

OLD = "ce798625e9c6c453aa452db7d372d8763a45a56ecc4fafca769fcd4e9104a346"
TRANSFER = "00000a3270e50726c37b101efd2e738010b81ed1f00fb3fbca17b93cab387dcd"
NEW = "7c407dd9ac6d04df3eae3a72d5a9c0c663952f41af2552dd2befb49dbf9c3d7b"
FIRST = "repeated"
NEXT = "additional"
STREAM = ("ink", "replaced")
WRITE = (*history.FULL, "stages", "name")
METHODS = ("spell", "student", *ARMS)
FREEZE = PUB / "freeze.json"
ROWS = HOME / "emissions"
first = history.first
FILES = (
    "research/emit_stream_deictic.py",
    "research/stream_referent_pairs.py",
    "research/stream_referents.py",
    "research/train_stream_deictic.py",
    "research/stream_exam_kit.py",
    "research/stream_foreign_features.py",
    "radial/stream_deictic.py",
    "radial/stream_illustrated_writer.py",
    "radial/stream_unified.py",
    "radial/stream_indication.py",
    "radial/stream_tape.py",
    "radial/stream_folio.py",
    "radial/stream_spot.py",
)


def authority(fit):
    assert __debug__ and sha(history.FREEZE) == OLD and sha(sources.RESERVE) == NEW
    earlier = read(history.FREEZE)
    config = history.settings(history.SELECTION, TRANSFER)
    assert config == earlier["settings"] and len(earlier["files"]) == 1650
    m = verify(fit)
    assert read(PUB / "books.json")["bindings"]["source"] == NEW
    assert sha(PUB / "books.json") == read(PUB / "interventions.json")["binding"]["books"]
    return dict(
        fit=fit,
        inputs=m["inputs"],
        controls=OLD,
        model=TRANSFER,
        previous=history.SELECTION,
        additional=NEW,
        settings=config,
        code={p: sha(p) for p in FILES},
    )


def bind(meta):
    return h(repr(sorted(meta.items())))


def cases():
    archive = read(history.FREEZE)
    texts = history.inputs(history.SELECTION)
    records = read(history.PANEL)["cases"]
    for i, (u, r, mark) in enumerate(zip(texts, records, archive["files"], strict=True)):
        old = history.restore_row(i, u["tag"], archive["digest"], mark)
        yield dict(phase=FIRST, i=i, index=r["index"], task=u["tag"]["route"]), u, old
    new = sources.inputs(NEW)
    for i, (s, tag) in enumerate(zip(new["questions"], read(sources.RESERVE)["cases"], strict=True)):
        assert s["id"] == i
        parts = [new["pictures"][p] if isinstance(p, int) else p for p in s["pieces"]]
        yield dict(phase=NEXT, i=i, index="fit", task=tag["task"]), parts, None


def intake(a, task, u):
    if task["phase"] == FIRST:
        return first.intake(a, u["tag"], u["body"])
    if all(isinstance(p, str) for p in u):
        return a.see("".join(u))
    pieces = []
    for part in u:
        if isinstance(part, str):
            pieces.extend(a.joint.alphabet.spelling.render(part.encode()).cells)
        else:
            glyph = fetch(a.model.shelf, part)
            assert part["digest"] == glyph.digest and glyph.text is None
            pieces.append(glyph)
    raw = Folio(tuple(pieces))
    q = a.see(raw.strip_labels())
    assert q.query.folio.fingerprint == raw.fingerprint
    return q


def methods(r):
    return METHODS[1:] if r["task"] in STREAM else METHODS


def record_logits(net, run):
    ledger = []

    def collect(module, args, values):
        ledger.append(values.detach())

    handle = net.register_forward_hook(collect)
    try:
        item = run()
    finally:
        handle.remove()
    (scores,) = ledger
    assert scores.ndim == 3 and scores.size(0) == 1 and scores.size(1) == scores.size(2)
    return item, scores[0]


def save_plane(scores):
    raw = scores.to(torch.float32).cpu().contiguous().numpy().astype("<f4", copy=False)
    return dict(n=len(raw), values=base64.b64encode(raw).decode("ascii"))


def plane(values):
    n = values["n"]
    x = np.frombuffer(base64.b64decode(values["values"], validate=True), dtype="<f4").reshape(n, n)
    assert 0 < n <= 256 and not np.isnan(x).any() and np.isfinite(x).any() and not np.isposinf(x).any()
    return x


def evidence(agent, author, models, task, u, baseline):
    started = time.perf_counter()
    q = intake(agent, task, u)
    elapsed = time.perf_counter() - started
    src = first.capture(q)
    tapes = [first.wire(agent.joint, q.query.folio)]
    if q.question is not None:
        tapes.append(first.wire(agent.joint, q.seen.folio))
    origins = {}
    if baseline:
        assert baseline["streams"] == tapes
        assert baseline["source"]["folio"] == src["folio"] and baseline["source"]["ask"] == src["ask"]
        for k, v in baseline["results"].items():
            if "reply" in v:
                origins[v["entry"]] = "prev:" + k
    results = {}
    time_spent = {}
    for name in methods(task):
        if baseline and name not in ARMS:
            results[name] = dict(archive=name)
            continue
        t = time.perf_counter()
        if task["task"] in STREAM:
            pointer = models[name].locator
            item, logits = record_logits(pointer.net, lambda p=pointer: locate(p, agent, q))
            time_spent[name] = time.perf_counter() - t
            # A pure glyph output cannot require a text reading or a successful page lookup.
            results[name] = dict(
                call=item.trace(True),
                title=first.wire(agent.joint, item.result.visual),
                scores=save_plane(logits),
            )
            continue
        if task["task"] == "name" and name != "spell":
            model = models[name]
            visit, logits = record_logits(model.locator.net, lambda m=model: m.consult(q))
        else:
            visit = (models[name] if name != "spell" else author).consult(q)
        time_spent[name] = time.perf_counter() - t
        page = visit.page
        r = dict(
            call=visit.title.trace(True),
            title=first.wire(agent.joint, visit.title.result.visual),
            literal=visit.literal,
            found=page.head if page else None,
            entry=h(page.text()) if page else None,
        )
        if task["task"] == "name" and name != "spell":
            r["scores"] = save_plane(logits)
        if task["task"] in WRITE:
            key = r["entry"]
            if key in origins:
                r["reuse"] = origins[key]
            else:
                t = time.perf_counter()
                output = author.write(q, visit)
                dt = time.perf_counter() - t
                out = first.store(agent, output)
                trace = out.pop("trace")
                assert trace["call"] == r["call"] and out.pop("title") == r["title"]
                r.update(seconds=dt, reply={**out, **{k: trace[k] for k in ("answer", "illustrations")}})
                origins[key] = name
        results[name] = r
    return dict(source=src, streams=tapes, results=results, cost=time_spent, camera=elapsed)


def get(task):
    p = ROWS / task["phase"] / f"{task['i']:04d}.jsonl.gz"
    return p, p.with_suffix(".seal")


def answer(observation, original, key):
    if key.startswith("prev:"):
        return original["results"][key[5:]]
    return observation["results"][key]


def recover(identity, task, original, pin):
    path, mark = get(task)
    if not pin or sha(mark) != pin:
        raise ValueError("Missing original receipt")
    link = read(mark)
    assert link["identity"] == identity and link["case"] == task and link["owner"]
    (x,) = load_rows(path, link["sha"])
    assert tuple(x["results"]) == methods(task)
    for name, v in x["results"].items():
        if "archive" in v:
            assert original and name not in ARMS and v == dict(archive=name)
            continue
        assert v["call"] and v["title"]
        if task["phase"] == NEXT and task["task"] != "stages" and name != "spell":
            raw = plane(v["scores"])
            at = v["call"]["selected"]
            assert divmod(int(raw.argmax()), len(raw)) == (at["begin"], at["end"] - 1)
            assert at["field"] == "question" and len(raw) == len(x["source"]["ask"])
        if task["task"] not in WRITE:
            assert not set(v) & {"reply", "reuse"}
        elif "reuse" in v:
            prior = answer(x, original, v["reuse"])
            assert prior["entry"] == v["entry"] and prior["found"] == v["found"] and "reply" in prior
            assert "reply" not in v and (
                v["reuse"].startswith("prev:") or METHODS.index(v["reuse"]) < METHODS.index(name)
            )
        else:
            assert v["reply"]["answer"] and v["reply"]["visual"] and v["reply"]["page"]
    return x, link["owner"]


def budgets():
    root = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    q, p = map(int, (root / "cpu.max").read_text().split())
    assert (
        q <= 2 * p
        and not int((root / "memory.swap.max").read_text())
        and int((root / "memory.max").read_text()) <= 16 * 2**30
    )


def main(fit):
    t = time.perf_counter()
    budgets()
    assert not FREEZE.exists()
    meta = authority(fit)
    identity = bind(meta)
    inputs = meta["settings"]
    owner = os.environ["INVOCATION_ID"]
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with job(0.75) as gpu:
        assert gpu.world == 1 and "4090" in torch.cuda.get_device_name()
        a, card = first.Model.load(
            first.DEPLOY, device=gpu.device, expected=inputs["writer"]["parent"]["card"]
        )
        before = a.model.shelf
        results = []
        usage = Counter()
        generation = Counter()
        owners = Counter()
        try:
            author = first.Illustrator.attach(a, card, first.AUTH)
            models = {k: first.Reader(author, load(fit, k, gpu.device)) for k in ARMS}
            models["student"] = first.Reader(
                author, history.transferred.restore(TRANSFER, device=gpu.device)
            )
            with history.reader("test", pictures=False) as test:
                books = {"test": test, "fit": before}
                assert {k: s.identity for k, s in books.items()} == inputs["indices"]
                for task, u, old in cases():
                    a.model.shelf = books[task["index"]]
                    path, record = get(task)
                    if not record.exists():
                        x = evidence(a, author, models, task, u, old)
                        write(
                            record,
                            dict(identity=identity, case=task, sha=save_rows(path, [x]), owner=owner),
                        )
                    p = sha(record)
                    item, src = recover(identity, task, old, p)
                    results.append(p)
                    usage.update(item["cost"])
                    owners[src] += 1
                    generation[task["task"]] += sum("reply" in obj for obj in item["results"].values())
                    if len(results) % 100 == 0 or task["i"] == 0:
                        print(
                            task["phase"],
                            len(results),
                            sum(generation.values()),
                            round(time.perf_counter() - t, 2),
                            flush=True,
                        )
        finally:
            a.model.shelf = before
            a.close()
        assert authority(fit) == meta and len(results) == 1650 + read(sources.RESERVE)["n"]
        bill = resources(t)
        assert bill["allocated"] < 20 * 2**30 and bill["swap"] == 0
        write(
            FREEZE,
            dict(
                meta=meta,
                identity=identity,
                files=results,
                owners=owners,
                cost=bill,
                lookup=usage,
                written=generation,
            ),
        )
        print(sha(FREEZE), usage, generation, bill)


if __name__ == "__main__":
    main(*sys.argv[1:])
