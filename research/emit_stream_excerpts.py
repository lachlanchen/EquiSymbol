"""Independent native consultation, free picture-text answers and joint closure."""

from __future__ import annotations
from collections import Counter
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from radial.stream_atlas import features, normalize, luminance
from radial.stream_codec import V
from radial.stream_folio import Folio
from radial.stream_illustrated_writer import Illustrator
from radial.stream_excerpt_reader import attach, CHOSEN, NATIVE, ASSISTANT
from radial.stream_local_words import Bound, realize
from radial.stream_edition import bind_page
from radial.stream_unified import Model
from research import emit_stream_dialogue as writer
from research import train_stream_excerpts as train
from research import stream_excerpt_sources as docs
from research import stream_excerpt_panel as panel
from research.stream_foreign_features import resources
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.stream_history_pairs import h
from research.emit_stream_inline import cpu, receipt

ARMS = ("prior", "continued")
JOINT = panel.OUT / "freeze.json"
FILES = (
    "research/emit_stream_excerpts.py",
    "research/stream_excerpt_sources.py",
    "research/emit_stream_dialogue.py",
    "research/stream_exam_kit.py",
    "radial/stream_excerpt_reader.py",
    "radial/stream_unified.py",
    "radial/stream_illustrated_writer.py",
    "radial/stream_tape.py",
    "radial/stream_folio.py",
    "radial/stream_atlas.py",
    "radial/stream_codec.py",
    "radial/stream_illustrate.py",
    "radial/stream_local_words.py",
    "radial/stream_mix_decode.py",
    "radial/stream_edition.py",
    "radial/stream_language.py",
    "radial/stream_shelf.py",
    "radial/stream_exchange.py",
)


def bindings():
    return {f: sha(f) for f in FILES}


def validate(source, candidate):
    if (
        not __debug__
        or not candidate
        or sha(train.MODEL) != candidate
        or not source
        or sha(docs.OUT) != source
    ):
        raise ValueError("Training and prompt release needed")
    fitted = read(train.MODEL)
    fixed, _, manifest = train.checked(fitted["data"], fitted["checks"])
    assert fitted["bindings"] == fixed and fitted["weights"] == sha(train.WEIGHTS)
    assert fitted["steps"] == manifest["order"]["updates"] and not fitted["cost"]["swap"]
    return dict(
        bindings=bindings(), sources=source, candidate=candidate, backbone=NATIVE, predecessor=CHOSEN
    )


def locations(arm):
    assert arm in ARMS
    return panel.OUT / ("emit-" + arm + ".json"), panel.HERE / ("emit-" + arm)


def render_lookup(agent, calls, roster, requests, records, folder):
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
                asked = docs.reopen(agent.joint, docs.FOLDER, q["packet"])
                ids = bind_page(agent.joint.alphabet.encode, asked.project(), line).prompt
                additional.append(dict(index=i, view="consult", article=ptr, prompt=ids))
                row["article"] = ptr
            logs.append(row)
    save_rows(folder / "visits.jsonl.gz", logs)
    write(folder / "extra.json", pages)
    save_rows(folder / "additional.jsonl.gz", additional)
    return pages, additional, dict(physical_extra=len(pages), seconds=perf_counter() - t, **counts)


def collect(joint, records, extra, folder):
    idx = {}
    bank = []
    for collection, root in ((records, docs.FOLDER), (extra, folder)):
        for p in collection:
            if not p["bank"]:
                continue
            cells = docs.reopen(joint, root, p["sha"])
            _, originals = docs.inspect(cells)
            assert [g.digest for g in originals] == p["bank"]
            for g in originals:
                i = idx.setdefault(g.digest, len(idx))
                if i == len(bank):
                    bank.append(g)
                assert g.rgba == bank[i].rgba and g.width == bank[i].width
    return idx, bank


@torch.inference_mode()
def answer(engine, folder, requests, pages, extra, batches):
    start = perf_counter()
    idx, bank = collect(engine.joint, pages, extra, folder)
    visible = pages + extra
    voxels = np.stack([normalize(luminance(g)) for g in bank])
    vectors = features(engine.reader.model, torch.from_numpy(voxels), engine.reader.views, cap=256)
    torch.cuda.synchronize()
    optics = perf_counter() - start
    rows = []
    stats = {}
    for length in (112, 256):
        indices = [
            j
            for j, b in enumerate(batches)
            if (requests[b["index"]]["set"] in ("dev", "test")) == (length == 112)
        ]
        prompts = []
        for j in indices:
            b = batches[j]
            a = visible[b["article"]]
            prompts.append(Bound(tuple(b["prompt"]), (), tuple(idx[k] for k in a["bank"])))
        print("start", length, len(indices), round(perf_counter() - start, 2), flush=True)
        calls, stats[str(length)] = writer.emit(
            engine, engine.joint, vectors, prompts, indices, native=True, length=length
        )
        rows.extend(calls)
    rows.sort(key=lambda r: r["id"])
    assert [c["id"] for c in rows] == list(range(len(batches)))
    save_rows(folder / "answers.jsonl.gz", rows)
    return dict(batches=stats, seconds=perf_counter() - start, unique_images=len(bank), optics=optics)


def bound(start):
    x = resources(start)
    if (
        x["swap"]
        or x["allocated"] > 19 * 2**30
        or x["cgroup_peak"] > 20 * 2**30
        or x["wall_seconds"] > 14400
    ):
        raise ValueError("Outside GPU limits")
    return x


@torch.inference_mode()
def trial(arm, source, candidate):
    clock = perf_counter()
    path, target = locations(arm)
    assert not path.exists() and not target.exists()
    release = validate(source, candidate)
    requests, roster, pages, prompts = docs.inputs(source)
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
            Illustrator.attach(agent, card, CHOSEN) if arm == "prior" else attach(agent, card, candidate)
        )
        assert engine.joint.start == V and engine.module.learned == 1357698
        torch.cuda.synchronize()
        loading = perf_counter() - mark
        with TemporaryDirectory(dir=panel.HERE) as tmp:
            folder = Path(tmp)
            ask = [Bound(tuple(q["lookup"]), (), ()) for q in requests]
            calls, keys = writer.emit(
                engine, agent.joint, None, ask, list(range(len(ask))), native=True, length=96
            )
            extra, additional, consulted = render_lookup(agent, calls, roster, requests, pages, folder)
            report = answer(engine, folder, requests, pages, extra, prompts + additional)
            assert bindings() == release["bindings"]
            data = dict(
                **release,
                model=arm,
                lookup=keys,
                load=loading,
                pages=consulted,
                reply=report,
                assets={k.name: sha(k) for k in sorted(folder.iterdir())},
                cost=bound(clock),
            )
            folder.rename(target)
        write(path, data)
        print("sealed", sha(path), arm, data["cost"], flush=True)
    finally:
        agent.close()


def rows(arm, pin, release):
    f, d = locations(arm)
    assert pin and sha(f) == pin
    meta = read(f)
    assert meta["model"] == arm and all(meta[k] == v for k, v in release.items())
    assert all(sha(d / name) == addr for name, addr in meta["assets"].items())
    visits, extra, answers = [
        list(load_rows(d / name, meta["assets"][name]))
        for name in ("visits.jsonl.gz", "additional.jsonl.gz", "answers.jsonl.gz")
    ]
    return visits, extra, answers, read(d / "extra.json")


def seal(source, candidate, old, new):
    t = perf_counter()
    cg = cpu()
    assert not JOINT.exists()
    release = validate(source, candidate)
    q, a, p, b = docs.inputs(source)
    hashes = dict(zip(ARMS, (old, new), strict=True))
    details = {}
    for arm, pin in hashes.items():
        v, m, c, e = rows(arm, pin, release)
        assert [k["index"] for k in v] == list(range(len(q)))
        assert [k["id"] for k in c] == list(range(len(b) + len(m)))
        assert [k["index"] for k in m] == [r["index"] for r in v if not r["equivalent"]]
        assert all(0 <= r["article"] < len(p) + len(e) for r in m)
        details[arm] = dict(
            lookups=len(v),
            physical=len(c),
            reused=len(v) - len(m),
            logical=len(b) + len(v),
            extra_pages=len(e),
        )
    write(JOINT, dict(**release, arms=hashes, totals=details, cost=receipt(cg, t)))
    print("sealed", sha(JOINT), details, flush=True)


def verified(pin):
    if not pin or sha(JOINT) != pin:
        raise ValueError("Sealed pair required")
    meta = read(JOINT)
    release = validate(meta["sources"], meta["candidate"])
    assert all(meta[k] == v for k, v in release.items()) and set(meta["arms"]) == set(ARMS)
    ledgers = {arm: rows(arm, meta["arms"][arm], release) for arm in ARMS}
    return meta, docs.inputs(meta["sources"]), ledgers


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        trial(*sys.argv[1:])
