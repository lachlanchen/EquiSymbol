"""Free visual answers to unfamiliar drawings under input-only interventions."""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from radial.stream_affinity import second
from radial.stream_atlas import luminance, normalize
from radial.stream_brush import tile
from radial.stream_folio import Glyph
from radial.stream_local_words import Line, Message
from radial.stream_visual_match import Compatibility, InkStem, RULES, prompt, OLD
from research import emit_stream_affinity as past
from research import grade_stream_practice as previous
from research.emit_stream_practice import model, sha
from research.prepare_stream_visual_match import (
    PUB,
    LOCAL,
    attest,
    source,
    SHAPES,
    CASES,
    PIXELS,
    load_rows,
    save_rows,
    hash_bytes,
    write,
    read,
)
from research.train_stream_visual_match import (
    STEM,
    bank,
    weights,
    MODELS,
    count,
    resources,
    gpu,
    DECLARATIONS,
)
from research.stream_mixed_cases import ASK

PLAN, TRIAL, AFFINITY = [
    "d57fdb27914fa2bbb063326d01950e794bb0054b5faff5cc6e54183ff9b724d3",
    "7582a8b8441b0ac8069ecfe817e6f6c328ab29086767db7100eb120fbb95990c",
    "d73c2217e153871552fdef6035de794340abfb4124e3910497c2e7fed1e76b3a",
]
FREEZE = PUB / "freeze.json"
REQUESTS = LOCAL / "bound.jsonl.gz"
PRIOR = past.PUBLIC / "result.json"
FILES = (
    "research/emit_stream_visual_match.py",
    "research/prepare_stream_visual_match.py",
    "research/stream_mixed_cases.py",
    "research/grade_stream_practice.py",
    "radial/stream_local_words.py",
    "research/stream_mixed_material.py",
)
OLD_SET = "reading"
NEW_SET = "pairs"


def file(group, rule):
    if group not in (OLD_SET, NEW_SET) or rule not in RULES:
        raise KeyError((group, rule))
    return LOCAL / f"{group}.{rule}.jsonl.gz"


def identities(fit, panel):
    h, pins = past.verify(PLAN, TRIAL)
    if sha(PRIOR) != AFFINITY:
        raise ValueError("Unverified earlier responses")
    corpus = source(panel)
    if corpus["fit"] != fit:
        raise ValueError("Weights must precede question selection")
    state = attest(fit)
    pins.update({p: sha(p) for p in (*DECLARATIONS, *FILES)})
    return h, dict(fit=fit, corpus=panel, programs=pins, previous=AFFINITY), corpus, state


def library(doc):
    """Load only RGBA and dimensions, without class labels, corpus or hand."""
    glyphs = []
    order = {}
    with PIXELS.open("rb") as frames:
        for r in load_rows(SHAPES, doc["descriptions"]):
            assert set(r) == {"rgba", "offset", "size", "address"}
            assert frames.tell() == r["offset"] and r["address"] not in order
            w, h = r["size"]
            raw = frames.read(w * h * 4)
            assert hash_bytes(raw) == r["rgba"]
            order[r["address"]] = len(glyphs)
            glyphs.append(Glyph(w, h, raw))
        assert not frames.read(1)
    assert len(glyphs) == doc["recordings"]
    return glyphs, order


def compose(item):
    if set(item) != {"id", "pairs", "query", "language", "variant"} or len(item["pairs"]) != 8:
        raise ValueError("Input must be label-free")
    page = []
    for a, b in item["pairs"]:
        if page:
            page.append("\n")
        page.extend((a, " → ", b))
    left, right = ASK[item["language"]][item["variant"]]
    return Message(Line((left, item["query"], right)), Line(tuple(page)))


def assemble(doc, joint):
    pictures, order = library(doc)
    requests = []
    for i, q in enumerate(load_rows(CASES, doc["prompts"])):
        bound = compose(q).bind(joint.alphabet.encode)
        if (
            i != q["id"]
            or bound.target
            or len(bound.positions) != 17
            or len(bound.objects) not in (16, 17)
        ):
            raise ValueError("Unexpected number of image addresses")
        if len(bound.prompt) + model.LIMIT > 1024:
            raise ValueError("Prompt truncation")
        slots = [order[o] for o in bound.objects]
        requests.append(dict(id=i, objects=slots, visual=list(bound.prompt)))
    assert len(requests) == doc["cases"]
    return pictures, requests


def regression(h):
    archive = model.validate(h["test"])
    glyphs = model.images(archive)
    inputs = model.requests(archive, glyphs)
    # The earlier test condition is used solely for reserving the 800 whole requests.
    groups = {r["id"]: r["condition"] for r in load_rows(previous.OLD, read(past.SCORED)["reused"])}
    assert set(groups) == set(range(len(inputs)))
    rows = [r for r in inputs if groups[r["id"]] == "reading.whole"]
    assert len(rows) == 800
    return glyphs, rows


@torch.inference_mode()
def sensors(glyphs, base, practice, writing, device):
    batch = []
    for g in glyphs:
        x = normalize(luminance(g))
        y = tile(g.original())
        batch.append(np.stack((x, np.zeros_like(x) if y is None else y)))
    views = bank(base, writing, torch.from_numpy(np.stack(batch)), device)
    second_view = past.first.descriptor(practice, glyphs)
    count_zero = int((views[:, :OLD] == 0).all(1).sum().item())
    return views[:, :OLD].contiguous(), second_view, views[:, OLD:].contiguous(), count_zero


@torch.inference_mode()
def answers(system, adapter, records, rule, descriptors, net):
    base, metric, hand = descriptors
    extra = {"original": None, "practice": metric, "brush": hand, "joint": hand, "calibrated": None}[
        rule
    ]
    check = model.FieldComparison(adapter)
    writer = model.Decoder(system.net, check)
    feedback = model.Feedback()
    rows = [None] * len(records)
    batches = 0
    torch.cuda.synchronize()
    clock = time.perf_counter()
    for ids in model.batches(records):
        batch = [records[j] for j in ids]
        p = prompt(batch, writer.device, base, rule, comparison=extra, net=net)
        outputs = writer.generate(p, model.LIMIT, field=True, wire=feedback)
        for i, action, meta in zip(ids, outputs, check.pop(outputs), strict=True):
            rows[i] = dict(id=i, actions=list(action), stop=model.reference_stop(action), basis=meta)
        batches += 1
        if batches % 100 == 0:
            print(rule, batches, round(time.perf_counter() - clock, 2), flush=True)
    torch.cuda.synchronize()
    assert feedback.count == sum(len(r["actions"]) for r in rows)
    return rows, dict(
        requests=len(records),
        decisions=feedback.count,
        seconds=time.perf_counter() - clock,
        batches=batches,
        mode_changes=sum(r["basis"]["mode_changes"] for r in rows),
        slot_error=max(r["basis"]["slot_error"] for r in rows),
    )


def frozen(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Missing answer receipt")
    r = read(FREEZE)
    h, info, data, state = identities(r["bindings"]["fit"], r["bindings"]["corpus"])
    assert info == r["bindings"] and sha(REQUESTS) == r["requests"]
    assert set(r["outputs"]) == {NEW_SET, OLD_SET}
    for group in (NEW_SET, OLD_SET):
        assert tuple(r["outputs"][group]) == RULES
        for rule in RULES:
            assert sha(file(group, rule)) == r["outputs"][group][rule]["sha256"]
    return r, h, data


def main(fit, panel):
    start = time.perf_counter()
    model.cv2.setNumThreads(1)
    assert __debug__ and not FREEZE.exists() and not REQUESTS.exists()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with gpu() as (run, root):
        h, info, doc, state = identities(fit, panel)
        device = run.device
        system = model.restore("chosen", h["language"], device)
        _, joint = previous.language()
        adapter = model.load_fit(
            "visual", h["adapter"], h["language"], past.first.STROKE, system.net.cfg, device
        )
        base = past.first.encoder({}, "original", device)
        practice = second(device)
        writing = InkStem.load(STEM, state["stem"]["digest"], device)
        nets = {
            k: Compatibility.load(weights(k), state["models"][k]["sha256"], extra, device)
            for k, extra in MODELS.items()
        }
        inventory = dict(
            language=count(system.net),
            adapter=count(adapter),
            original=count(base),
            practice=count(practice),
            brush=count(writing),
            comparison=count(nets["joint"]),
        )
        print("restored", inventory, flush=True)
        files = {}
        stats = {}
        for group in (NEW_SET, OLD_SET):
            clock = time.perf_counter()
            glyphs, items = assemble(doc, joint) if group == NEW_SET else regression(h)
            if group == NEW_SET:
                planned = save_rows(REQUESTS, items)
            inputs = model.prepare(items, "visual")
            for r in inputs:
                assert not r.target
            base_x, ref_x, ink_x, missing = sensors(glyphs, base, practice, writing, device)
            torch.cuda.synchronize()
            stats[group] = dict(
                images=len(glyphs), empty=missing, preparation=time.perf_counter() - clock
            )
            print(group, stats[group], flush=True)
            files[group] = {}
            for rule in RULES:
                out, stats_run = answers(
                    system, adapter, inputs, rule, (base_x, ref_x, ink_x), nets.get(rule)
                )
                print(group, rule, stats_run, flush=True)
                assert len(out) == len(inputs) and not stats_run["mode_changes"]
                files[group][rule] = dict(sha256=save_rows(file(group, rule), out), **stats_run)
            del glyphs, items, inputs, base_x, ref_x, ink_x
        assert identities(fit, panel)[1] == info and time.perf_counter() - start < 5400
        write(
            FREEZE,
            dict(
                bindings=info,
                inventory=inventory,
                requests=planned,
                preparation=stats,
                outputs=files,
                resources=resources(run, root, start),
            ),
        )
        frozen(sha(FREEZE))
        print(sha(FREEZE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
