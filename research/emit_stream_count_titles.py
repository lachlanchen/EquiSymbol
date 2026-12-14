"""Write all four routes on both fixed panels before scoring any output."""

from __future__ import annotations

from time import perf_counter
import sys

import torch
from radial.stream_transferred import restore
from research import train_stream_count_titles as fit, emit_stream_question_transfer as previous
from research.stream_legend import write, read, sha
from research.stream_exam_kit import save_rows, load_rows

arms = ("spell", "student", "disabled", "counts")
DOC = fit.data.PUB / "freeze.json"
PANELS = ("earlier", "additional")
CODE = (
    "research/emit_stream_count_titles.py",
    "research/train_stream_count_titles.py",
    "radial/stream_ink_counts.py",
    "research/reserve_stream_ink_titles.py",
)
first = previous.first


def sources(pin):
    new = fit.authenticate(pin)
    if sha(previous.FREEZE) != fit.data.ARCHIVE:
        raise ValueError("Preserve original response set")
    spec = read(previous.FREEZE)["settings"]
    assert spec["fit"] == new["control"] and spec == previous.settings(spec["panel"], spec["fit"])
    config = dict(
        current=pin,
        parent=fit.data.ARCHIVE,
        old=spec["panel"],
        new=new["panel"],
        setup=spec,
        files={name: sha(name) for name in CODE},
    )
    return config, [
        (previous.inputs(spec["panel"]), read(previous.PANEL)),
        (fit.panel.public(new["panel"]), read(fit.data.HOME / fit.panel.LOCAL[1])),
    ]


def inference(agent, author, models, source):
    tag = source["tag"]
    t = perf_counter()
    item = first.intake(agent, tag, source["body"])
    snapshot = first.capture(item)
    camera = perf_counter() - t
    evidence = [first.wire(agent.joint, item.query.folio)]
    if item.question is not None:
        evidence.append(first.wire(agent.joint, item.seen.folio))
    results = {}
    cost = {}
    held = {}
    for arm in arms:
        start = perf_counter()
        action = (author if arm == "spell" else models[arm]).consult(item)
        cost[arm] = perf_counter() - start
        page = action.page
        found = page.head if page else None
        entry = previous.h(page.text()) if page else None
        record = dict(
            call=action.title.trace(True),
            title=first.wire(agent.joint, action.title.result.visual),
            literal=action.literal,
            found=found,
            entry=entry,
        )
        if tag["route"] in previous.FULL:
            reference = (found, entry)
            if reference in held:
                record["reuse"] = held[reference]
            else:
                t = perf_counter()
                answer = author.write(item, action)
                record["seconds"] = perf_counter() - t
                out = first.store(agent, answer)
                trace = out.pop("trace")
                assert trace["call"] == record["call"] and out.pop("title") == record["title"]
                record["reply"] = dict(
                    **out, illustrations=trace["illustrations"], answer=trace["answer"]
                )
                held[reference] = arm
        results[arm] = record
    return dict(tag=tag, camera=camera, source=snapshot, streams=evidence, results=results, cost=cost)


def path(name):
    return fit.data.HOME / (name + ".jsonl.gz")


def checked(row, request):
    tag = request["tag"]
    assert row["tag"] == tag and tuple(row["results"]) == arms
    for method, item in row["results"].items():
        if tag["route"] in previous.FULL:
            if "reuse" in item:
                earlier = row["results"][item["reuse"]]
                assert arms.index(item["reuse"]) < arms.index(method) and "reply" in earlier
                assert (earlier["found"], earlier["entry"]) == (item["found"], item["entry"])
            else:
                assert item["reply"]["answer"] and item["reply"]["visual"]
        else:
            assert not ("reply" in item or "reuse" in item)
    return row


def restore_panel(name, digest, requests):
    for row, original in zip(load_rows(path(name), digest), requests, strict=True):
        yield checked(row, original)


def complete(pin):
    if not __debug__ or not pin or sha(DOC) != pin:
        raise ValueError("External signature required")
    doc = read(DOC)
    binding, panels = sources(doc["bindings"]["current"])
    assert doc["bindings"] == binding and set(doc["output"]) == set(PANELS)
    for name, (requests, _) in zip(PANELS, panels, strict=True):
        column = doc["output"][name]
        assert (
            sum(1 for _ in restore_panel(name, column["digest"], requests))
            == len(requests)
            == column["n"]
        )
    return doc, panels


def answer(requests, manifest, shelves, author, agent, models):
    stats = 0
    for source, record in zip(requests, manifest["cases"], strict=True):
        agent.model.shelf = shelves[record["index"]]
        assert all(record[k] == v for k, v in source["tag"].items())
        yield inference(agent, author, models, source)
        stats += 1
        if stats % 100 == 0:
            print(stats, flush=True)


def main(pin):
    start = perf_counter()
    fit.admission()
    if DOC.exists() or any(path(k).exists() for k in PANELS):
        raise FileExistsError(DOC)
    config, cohorts = sources(pin)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with previous.job(0.75) as gpu:
        assert gpu.gpus == (0,)
        before = fit.energy(gpu.gpus)
        agent, card = first.Model.load(
            first.DEPLOY, device=gpu.device, expected=config["setup"]["writer"]["parent"]["card"]
        )
        home = agent.model.shelf
        output = {}
        try:
            author = first.Illustrator.attach(agent, card, first.AUTH)
            models = {"student": first.Reader(author, restore(fit.data.BASE, device=gpu.device))}
            for arm in ("disabled", "counts"):
                models[arm] = first.Reader(
                    author, fit.data.reader.restore(pin, device=gpu.device, enabled=arm == "counts")
                )
            with previous.reader("test", pictures=False) as other:
                shelves = dict(fit=home, test=other)
                assert {k: v.identity for k, v in shelves.items()} == config["setup"]["indices"]
                for name, (requests, manifest) in zip(PANELS, cohorts, strict=True):
                    t = perf_counter()
                    d = save_rows(path(name), answer(requests, manifest, shelves, author, agent, models))
                    output[name] = dict(digest=d, n=len(requests), wall_seconds=perf_counter() - t)
                    assert len(requests) == sum(1 for _ in restore_panel(name, d, requests))
                    print(name, output[name], flush=True)
        finally:
            agent.model.shelf = home
            agent.close()
        after = fit.energy(gpu.gpus)
        cost = fit.resources(start)
        assert cost["wall_seconds"] < 7200 and not cost["swap"] and cost["allocated"] < 19 * 2**30
        assert sources(pin)[0] == config
        write(DOC, dict(bindings=config, output=output, cost=cost, energy_mJ=[before, after]))
        print(sha(DOC), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
