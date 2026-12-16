"""Capture the bilingual, illustrated, arithmetic and passage responses.

The original conditions are read from their frozen ledgers. The 256-pair
translation cohort has no such ledger, so all three writers run on it.
"""

from collections import Counter
import sys
from time import perf_counter

import torch
from equisymbol.visual_language import VisualLanguage
from research.glyph_law.student import emit as before
from research.glyph_law.student.emit import base, old, limits, external, raw, src
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from . import engine as e, reserve as data, train


FRESH = "fresh"
KEEP = "retention"
OLDER = ("translations", "additional", KEEP)
ARMS = ("guided", *e.ARMS)
PUBLIC = data.PUBLIC / "tasks"
FREEZE = PUBLIC / "freeze.json"


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown writer")
    return PUBLIC / (arm + ".json")


def names(arm):
    if arm not in ARMS:
        raise ValueError("Unknown writer")
    return (FRESH,) if arm == "guided" else (FRESH, *OLDER)


def suites(task):
    return (task,) if task == FRESH else before.suites(task)


def binding(trial_pin):
    d = train.approve(trial_pin)
    panel = d["meta"]["panel"]
    return dict(
        trial=trial_pin,
        panel=panel,
        protocol=data.PROTOCOL,
        meta=d["meta"],
        sources={t: before.declarative(t) for t in OLDER},
        worker=sha(__file__),
    )


def prompts(task, inputs):
    return {task: data.prompts(inputs["panel"])} if task == FRESH else before.roster(task)


def trained(arm, pin, bindings):
    if arm == "guided":
        if pin != bindings["meta"]["guided"]:
            raise ValueError("Use the same original parent")
        return before.validated(arm, pin)
    report = train.validated(arm, pin, bindings["trial"])
    assert report["meta"] == bindings["meta"]
    return report["weights"]


def restore(arm, pin, signals, device):
    digest = trained(arm, pin, signals)
    model = VisualLanguage if arm == "guided" else e.writing.ContextWriting
    reader = e.learned.paths("shared")[1] / "weights.safetensors"
    weights = (
        e.student.LOCAL / "guided/writer.safetensors"
        if arm == "guided"
        else train.paths(arm)[1] / "writer.safetensors"
    )
    obj = model.load(
        reader,
        signals["meta"]["reader_weights"],
        weights,
        digest,
        arm="shared" if arm == "guided" else arm,
        device=device,
    )
    obj.writer.writer.spec = dict(replay=read(src.PUBLIC.parent / "fit.json")["replay"])
    count = 20732233 if arm == "guided" else 20732233 + e.writing.ADDED
    assert obj.inventory()["total"] == count and obj.inventory()["locked"]
    return obj


def audit(arm, digest, b):
    file = path(arm)
    if not __debug__ or not digest or sha(file) != digest:
        raise ValueError("Missing external response receipt")
    doc = read(file)
    assert doc["binding"] == b and doc["arm"] == arm and list(doc["tasks"]) == list(names(arm))
    assert doc["model"] == trained(arm, doc["release"], b)
    assert doc["inventory"]["writer_weights"] == doc["model"]
    assert doc["inventory"]["reader_weights"] == b["meta"]["reader_weights"]
    assert doc["inventory"]["locked"] and doc["inventory"]["camera_mode"] == "local"
    for task, stamp in doc["tasks"].items():
        group = prompts(task, b)
        assert set(group) == set(stamp) == set(suites(task))
        field = "id" if task != KEEP else "uid"
        for name, res in stamp.items():
            i = 0
            for i, (q, a) in enumerate(
                zip(group[name], load_rows(raw(task, arm, name), res["file"]), strict=True), 1
            ):
                if q[field] != a[field]:
                    raise ValueError("Wrong stimulus or order")
            assert i == res["n"] and i > 0
    limits(doc["cost"])
    return doc


def emit(arm, pin, trial_pin):
    start = perf_counter()
    src.bounds(16, True)
    if FREEZE.exists() or path(arm).exists():
        raise FileExistsError("Keep the original recordings")
    b = binding(trial_pin)
    for task in names(arm):
        if any(raw(task, arm, k).exists() for k in suites(task)):
            raise FileExistsError("Partial release already present")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with old.job(0.78) as owner, torch.inference_mode():
        assert owner.world == 1
        first = old.energy(owner.gpus)
        obj = restore(arm, pin, b, owner.device)
        params = obj.inventory()
        model = obj.writer
        torch.cuda.synchronize()
        init = perf_counter() - start
        print("restored", arm, round(init, 2), flush=True)
        outputs = {}
        for task in names(arm):
            reg = prompts(task, b)
            if task == KEEP:
                source = old.plan.Sources()
                cache = old.CameraCache(
                    model.writer.camera,
                    capacity=old.OPTIONS["cache_bytes"],
                    maximum=old.OPTIONS["max_items"],
                )
            replies = {}
            for name in suites(task):
                note = {k: Counter() for k in ("initial", "visits", "follow")}
                if task != KEEP:
                    rows = external.pictures(reg[task], model)
                else:
                    cache.clear()
                    rows = old.calls(name, model.writer, source, cache, reg, note)
                now = perf_counter()
                sign = save_rows(raw(task, arm, name), rows)
                torch.cuda.synchronize()
                replies[name] = dict(
                    file=sign,
                    n=len(reg[name]),
                    seconds=perf_counter() - now,
                    events={k: dict(v) for k, v in note.items()},
                )
                print("closed", task, name, len(reg[name]), round(perf_counter() - now, 2), flush=True)
                limits(old.resources(start))
            outputs[task] = replies
        end = old.energy(owner.gpus)
        cost = old.resources(start)
        limits(cost)
        assert b == binding(trial_pin)
        write(
            path(arm),
            dict(
                arm=arm,
                release=pin,
                model=model.digest,
                binding=b,
                init=init,
                inventory=params,
                tasks=outputs,
                start=first,
                end=end,
                cost=cost,
                board_joules=base.joules(first, end),
            ),
        )
        digest = sha(path(arm))
        audit(arm, digest, b)
        print("terminal", arm, digest, flush=True)


def verify(record):
    b = binding(record["trial"])
    assert record["binding"] == b and set(record["original"]) == set(OLDER)
    assert set(record["arms"]) == set(ARMS)
    releases = {k: audit(k, record["arms"][k], b) for k in ARMS}
    for task, previous in record["original"].items():
        root = before.sealed(task)
        if not __debug__ or sha(root) != previous:
            raise ValueError("Original independent closure changed")
        a = read(root)
        assert a["binding"] == b["sources"][task]
        loc = before.public(task, "guided")
        assert sha(loc) == a["arms"]["guided"]
        parent = read(loc)
        assert parent["model"] == releases["guided"]["model"]
        assert parent["release"] == b["meta"]["guided"]
    return releases


def seal(trial_pin, original, additional, retained, *new):
    src.bounds(8, False)
    if FREEZE.exists():
        raise FileExistsError("Already closed")
    record = dict(
        trial=trial_pin,
        binding=binding(trial_pin),
        arms=dict(zip(ARMS, new, strict=True)),
        original=dict(zip(OLDER, (original, additional, retained), strict=True)),
    )
    releases = verify(record)
    for task, pin in record["original"].items():
        _, prior = before.check(task, pin)
        assert prior["guided"]["model"] == releases["guided"]["model"]
    write(FREEZE, record)
    print("terminal", sha(FREEZE), flush=True)


def close(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Missing independent reply seal")
    doc = read(FREEZE)
    return doc, verify(doc)


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        emit(*sys.argv[1:])
