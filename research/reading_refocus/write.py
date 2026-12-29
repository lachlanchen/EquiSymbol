"""Run every camera on the same original pixels and questions, with one reader."""

from collections import Counter
from copy import deepcopy
from time import perf_counter
import sys
from zipfile import ZipFile
import torch
from safetensors.torch import load_file

from equisymbol import leaf
from equisymbol.printed_answer import extract
from research.press_test import native
from . import study as s, focus as f
from .study import c

ALL = ("original", *s.TRAINED)
SOURCE = [
    "equisymbol/" + name + ".py"
    for name in (
        "printed_answer",
        "camera_intervals",
        "ink_span/context",
        "ink_span/interval",
        "visual_dialogue/reading_edition",
        "branches/optics",
        "branches/sheet",
    )
]


def trained(pins):
    runs = {}
    for name, pin in zip(s.TRAINED, pins, strict=True):
        entry = s.read(name, pin)
        assert entry["arm"] == name[:-1] and entry["seed"] == s.SEEDS[int(name[-1]) - 1]
        assert (
            entry["steps"] == s.STEPS and entry["marks"] == s.LINES * s.STEPS * s.SIZE
        )
        assert entry["params"]["complete"] == 85836590
        s.asset(entry, name + ".safetensors")
        runs[name] = entry
    assert len(set(x["trained"] for x in runs.values())) == len(runs)
    assert len(set(x["preflight"] for x in runs.values())) == 1
    for i in (1, 2):
        seed = [runs[arm + str(i)] for arm in s.ARMS]
        for col in ("order", "layout", "views", "initial", "steps", "lines", "marks"):
            assert len({r[col] for r in seed}) == 1
    assert runs["labels1"]["views"] != runs["labels2"]["views"]
    return runs


def cameras(desk, states):
    original = desk.reader.model.optical.eye
    assert desk.reader.model.optical is desk.adaptive.optical
    signature = f.fingerprint(original)
    variants = dict(original=original)
    for name, entry in states.items():
        assert entry["initial"] == signature
        model = deepcopy(original)
        model.load_state_dict(load_file(s.asset(entry, name + ".safetensors")))
        assert torch.equal(original.basis, model.basis)
        assert f.fingerprint(model) == entry["trained"]
        variants[name] = model.eval().requires_grad_(False)
    return variants


def address(row, question, name, form):
    return dict(
        id=row["id"],
        question=question["id"],
        route="transfer",
        arm=name,
        form=form,
        media=row["media"][form],
        prompt=c.digest(question["q"]),
    )


def evaluate(z, row, question, form, arm, reader):
    header = address(row, question, arm, form)
    start = perf_counter()
    raw = s.cmrc.s.take(z, header["media"])
    try:
        returned = extract(reader, raw, question["q"])
    except ValueError as exc:
        torch.cuda.synchronize()
        return dict(
            header,
            seconds=perf_counter() - start,
            frame=0.0,
            model=None,
            delivery=None,
            status="reject",
            stop="reject",
            error=str(exc),
            complete=False,
            text=None,
            answer_boxes=[],
            source=[],
            boxes=[],
            hashes={},
            interval=None,
        ), {}
    elapsed = perf_counter() - start
    result = returned.answer
    files = {}
    if result.status == "complete":
        files = {"answer.eqg": result.eqg, "answer.png": result.png}
    details = dict(
        header,
        seconds=elapsed - returned.frame,
        frame=returned.frame,
        model=returned.model,
        delivery=returned.delivery,
        status=result.status,
        stop=result.status,
        boxes=returned.boxes,
        source=result.passage,
        interval=result.span,
        text=None,
        complete=result.status == "complete",
        answer_boxes=result.places or [],
        question_boxes=result.question,
        score=result.score,
        auto=returned.adaptive,
        hashes={k: c.digest(v) for k, v in files.items()},
    )
    assert elapsed >= returned.model + returned.delivery + returned.frame
    return details, files


def cycle(i):
    shift = i % len(ALL)
    return ALL[shift:] + ALL[:shift]


def predict(reader, variants, data, items):
    cache = set()
    rows = []
    counts = Counter()

    def generate(fd):
        with s.cmrc.s.archive(data, "media.zip") as z, ZipFile(fd, "w") as out:
            i = 0
            for j, row in enumerate(items):
                for question in row["questions"]:
                    for form in s.FORMS:
                        for arm in cycle(i):
                            reader.reader.model.optical.eye = variants[arm]
                            assert reader.adaptive.optical.eye is variants[arm]
                            torch.cuda.synchronize()
                            details, files = evaluate(
                                z, row, question, form, arm, reader
                            )
                            counts[arm, details["status"]] += 1
                            native.emit(rows, out, cache, details, files)
                        i += 1
                if j % 12 == 0:
                    print("article", j + 1, "responses", len(rows), flush=True)

    files = {
        "packets.zip": c.install(s.W / "packets.zip", generate),
        "responses.gz": c.rows(s.W / "responses.gz", rows),
    }
    assert len(rows) == 96 * 2 * 3 * 7
    return dict(
        files=files,
        calls=len(rows),
        entries=len(cache),
        statuses={
            name: {state: n for (key, state), n in counts.items() if key == name}
            for name in ALL
        },
    )


@torch.inference_mode()
def main(review, *pins):
    t, b = s.begin(
        "write",
        s.R / "write.py",
        s.R / "focus.py",
        *SOURCE,
        *native.CODE,
        s.cmrc.s.R / "native.py",
        *[s.path(x) for x in s.TRAINED],
        gpu=True,
    )
    decision = s.condition(review)
    runs = trained(pins)
    pre = s.read("preflight", runs["labels1"]["preflight"])
    assert s.read("course", pre["course"])["decision"] == decision
    assert not torch.cuda.is_initialized()
    f.setup(512243)
    initial = s.old.energy()
    tic = perf_counter()
    desk = leaf.restore("cuda", study=True)
    torch.cuda.synchronize()
    load_s = perf_counter() - tic
    resident = torch.cuda.memory_allocated()
    variants = cameras(desk, runs)
    start = perf_counter()
    # Preheat with a typeset field outside the evaluation, with no answer key.
    warm = leaf.png(leaf.surface("北京大学位于北京。", True).picture)
    for eye in variants.values():
        desk.reader.model.optical.eye = eye
        extract(desk, warm, "大学在哪里？")
    torch.cuda.synchronize()
    warm_s = perf_counter() - start
    with s.cmrc.edition() as q:
        data, items = q.inputs(s.QUESTIONS)
        details = predict(desk, variants, data, items)
    assert all(f.fingerprint(variants[k]) == v["trained"] for k, v in runs.items())
    assert f.fingerprint(variants["original"]) == pre["initial"]
    board = s.board(initial)
    s.publish(
        "write",
        t,
        b,
        models=dict(zip(s.TRAINED, pins, strict=True)),
        articles=len(items),
        load_s=load_s,
        prime_s=warm_s,
        base_bytes=resident,
        reader=desk.stamp,
        source=s.QUESTIONS,
        decision=decision,
        board=board,
        **details,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
