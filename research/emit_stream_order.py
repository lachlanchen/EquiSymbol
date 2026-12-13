"""Collect blind answers on the old tasks and fresh questions before opening any reference."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
import cv2
import torch

from radial.stream_codec import V
from radial.stream_folio import Folio
from radial.stream_excerpt_reader import NATIVE, ASSISTANT
from radial import stream_placement_reader as placement
from radial.stream_local_words import Bound, realize
from radial.stream_edition import bind_page
from radial.stream_unified import Model
from research import emit_stream_excerpts as initial
from research import stream_excerpt_sources as docs
from research import train_stream_order as train
from research.stream_exam_kit import save_rows, load_rows
from research.stream_history_pairs import h
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

qs = train.qs
PROOF = "c039ff33421a8281a3d33fc4391cc0c03d4754528f359761c75caa118e0ec049"
BASE = "c9c6b74fdcd20b8fc9e2d25dc14e00410bbfad5b2af23b12c568f243f76523d3"
ARMS = ("inherited", "late", "early")
PACKS = ("original", "fresh")
RELEASE = qs.PUB / "freeze.json"


def layout(fresh):
    if not fresh:
        return docs.inputs(qs.EARLIER)
    q, records, pages, b = qs.cases(train.data.QUESTIONS)

    def local(x):
        return dict(x, index=x["index"] - qs.OLD)

    requests = [local(r) for r in q[qs.OLD :]]
    prompts = [local(p) for p in b if p["index"] >= qs.OLD]
    assert len(prompts) == 3 * len(requests) == 3 * qs.NEW
    return requests, records, pages, prompts


def contract(late, early, recipe):
    learned = {
        mode: train.verify(mode, digest, PROOF, recipe)
        for mode, digest in zip(ARMS[1:], (late, early), strict=True)
    }
    for k in (
        "parent",
        "procedure",
        "minibatches",
        "checks",
        "bindings",
        "steps",
        "seed",
        "predecessor",
        "images",
        "updated",
        "data",
    ):
        if learned["late"][k] != learned["early"][k]:
            raise ValueError("Matched training changed on " + k)
    assert learned["early"]["weights"] != learned["late"]["weights"]
    assert initial.sha(initial.JOINT) == BASE
    return dict(
        procedure=recipe,
        materials=PROOF,
        questions=train.data.QUESTIONS,
        old=BASE,
        fits=dict(inherited=qs.FIT, late=late, early=early),
        bindings=initial.bindings()
        | {
            str(p): sha(p)
            for p in (
                "research/emit_stream_order.py",
                "radial/stream_placement_reader.py",
                "research/train_stream_order.py",
            )
        },
    )


def locations(arm, pack=None):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    register = qs.PUB / ("emit-" + arm + ".json")
    if pack is None:
        return register
    if pack not in PACKS:
        raise ValueError("Unknown study")
    if pack == "original" and arm == "inherited":
        return initial.locations("continued")[1]
    return qs.PRIVATE / ("emit-" + arm) / pack


def render_lookup(agent, calls, roster, requests, records, folder, fresh):
    t = perf_counter()
    pages = []
    additional = []
    extra = {}
    logs = []
    counts = Counter()
    stack, db = docs.openbooks()
    with stack:
        for i, (q, c) in enumerate(zip(requests, calls, strict=True)):
            assert q["index"] == i == c["id"] and c["stop"] != "capacity"
            raw = realize(agent.joint, Folio(()), c["actions"])
            assert c["stop"] == raw.stop
            literal = raw.raw if raw.valid_utf8 and raw.stop == "eos" else None
            spec = roster[q["article"]]
            part = spec["repository"]
            page = db[part].lookup(literal)
            signature = h(page.text()) if page else None
            same = signature == spec["record"]
            counts["same" if same else "other" if page else "not_found"] += 1
            row = dict(index=i, call=c, record=signature, selection=literal, equivalent=same)
            if same:
                row["article"] = spec["given"]
            else:
                if (part, signature) not in extra:
                    desc, line = docs.picture(agent.joint, db[part], page, folder)
                    ptr = len(records) + len(pages)
                    pages.append(desc)
                    extra[part, signature] = (ptr, line)
                ptr, line = extra[part, signature]
                asked = docs.reopen(agent.joint, qs.FOLDER if fresh else docs.FOLDER, q["packet"])
                ids = bind_page(agent.joint.alphabet.encode, asked.project(), line).prompt
                additional.append(dict(index=i, view="consult", article=ptr, prompt=ids))
                row["article"] = ptr
            logs.append(row)
    save_rows(folder / "visits.jsonl.gz", logs)
    write(folder / "extra.json", pages)
    save_rows(folder / "additional.jsonl.gz", additional)
    return pages, additional, dict(physical_extra=len(pages), seconds=perf_counter() - t, **counts)


def block(engine, agent, pack, folder):
    fresh = pack == "fresh"
    requests, roster, pages, prompts = layout(fresh)
    folder.mkdir()
    ask = [Bound(tuple(q["lookup"]), (), ()) for q in requests]
    calls, keys = initial.writer.emit(
        engine, agent.joint, None, ask, list(range(len(ask))), native=True, length=96
    )
    extra, additional, selected = render_lookup(agent, calls, roster, requests, pages, folder, fresh)
    report = initial.answer(engine, folder, requests, pages, extra, prompts + additional)
    assert len(prompts) + len(additional) == sum(a["n"] for a in report["batches"].values())
    return dict(
        lookup=keys,
        pages=selected,
        reply=report,
        assets={f.name: sha(f) for f in sorted(folder.iterdir())},
    )


@torch.inference_mode()
def trial(arm, late, early, recipe):
    clock = perf_counter()
    path = locations(arm)
    target = locations(arm, "fresh").parent
    assert not path.exists() and not target.exists()
    release = contract(late, early, recipe)
    cv2.setNumThreads(1)
    if (
        torch.cuda.device_count() != 1
        or "4090" not in torch.cuda.get_device_name()
        or torch.cuda.mem_get_info()[0] < 8 * 2**30
    ):
        raise RuntimeError("one 4090 required")
    torch.cuda.set_per_process_memory_fraction(
        19 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    mark = perf_counter()
    agent, card = Model.load(ASSISTANT, device="cuda", expected=NATIVE)
    try:
        engine = (
            initial.attach(agent, card, qs.FIT)
            if arm == "inherited"
            else placement.attach(agent, card, arm, release["fits"][arm])
        )
        assert engine.joint.start == V and engine.module.learned == 1357698
        torch.cuda.synchronize()
        loading = perf_counter() - mark
        with TemporaryDirectory(dir=qs.PRIVATE) as tmp:
            folder = Path(tmp)
            blocks = {}
            for pack in PACKS:
                if pack == "original" and arm == "inherited":
                    blocks[pack] = dict(reused=sha(initial.locations("continued")[0]))
                    continue
                blocks[pack] = block(engine, agent, pack, folder / pack)
            assert release == contract(late, early, recipe)
            stats = initial.bound(clock)
            folder.rename(target)
        write(path, dict(**release, arm=arm, blocks=blocks, load=loading, cost=stats))
        print("sealed", arm, sha(path), stats, flush=True)
    finally:
        agent.close()


def rows(arm, pack, record, old):
    if arm == "inherited" and pack == "original":
        assert record == dict(reused=old[0]["arms"]["continued"])
        return old[2]["continued"]
    folder = locations(arm, pack)
    assets = record["assets"]
    assert {f.name: sha(f) for f in folder.iterdir()} == assets
    visits, m, c = [
        list(load_rows(folder / name, assets[name]))
        for name in ("visits.jsonl.gz", "additional.jsonl.gz", "answers.jsonl.gz")
    ]
    return visits, m, c, read(folder / "extra.json")


def valid(release, pins):
    old = initial.verified(BASE)
    inputs = {"original": old[1], "fresh": layout(True)}
    assert len(inputs["original"][0]) == qs.OLD and len(inputs["fresh"][0]) == qs.NEW
    docs_and_calls = {}
    total = {}
    assert set(pins) == set(ARMS)
    for arm, pin in pins.items():
        f = locations(arm)
        assert pin and sha(f) == pin
        content = read(f)
        assert content["arm"] == arm and all(content[k] == v for k, v in release.items())
        total[arm] = {}
        for pack in PACKS:
            v, m, c, e = rows(arm, pack, content["blocks"][pack], old)
            q, _, p, b = inputs[pack]
            assert [a["index"] for a in v] == list(range(len(q))) == [a["call"]["id"] for a in v]
            assert [a["id"] for a in c] == list(range(len(b) + len(m)))
            assert [a["index"] for a in m] == [a["index"] for a in v if not a["equivalent"]]
            assert all(len(p) <= a["article"] < len(p) + len(e) for a in m)
            assert all(a["stop"] in ("capacity", "cap", "eos") for a in c)
            docs_and_calls[arm, pack] = (v, m, c, e)
            total[arm][pack] = dict(
                questions=len(v),
                physical=len(c),
                lookup_reuse=len(v) - len(m),
                logical=len(b) + len(v),
                additional_pages=len(e),
            )
    return inputs, docs_and_calls, total


def seal(late, early, recipe, *emissions):
    t = perf_counter()
    cg = cpu()
    assert not RELEASE.exists()
    release = contract(late, early, recipe)
    pins = dict(zip(ARMS, emissions, strict=True))
    _, _, totals = valid(release, pins)
    write(RELEASE, dict(**release, outputs=pins, totals=totals, cost=receipt(cg, t)))
    print("sealed", sha(RELEASE), totals, flush=True)


def verified(pin):
    if not pin or sha(RELEASE) != pin:
        raise ValueError("Three writers required")
    info = read(RELEASE)
    release = contract(info["fits"]["late"], info["fits"]["early"], info["procedure"])
    assert all(info[k] == v for k, v in release.items())
    inputs, ledgers, totals = valid(release, info["outputs"])
    assert totals == info["totals"]
    return info, inputs, ledgers


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        trial(*sys.argv[1:])
