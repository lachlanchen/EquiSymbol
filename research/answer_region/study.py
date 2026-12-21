"""Receipts for a single first-pass field. Source questions and replies stay private."""

from pathlib import Path
from contextlib import contextmanager
import os
import torch
from research.visual_dialogue import common as c
from . import fetch

A = fetch.ROOT
W = fetch.STORE / "receipts"
R = Path("research/answer_region")
M = c.M
WEIGHT = Path("models/glyph-stream/answer-region/response.safetensors")
INK = Path("models/glyph-stream/ink-prediction/ink.safetensors")
METHOD = "ef0f2968756fe3cb2bbe4021bee3fc43060244726fd8f57fbbea180cf82e1932"
PROOF = "26afbc38df26200fe1504f680745bf9b4c0b9cdb87516506b5bab1ba8a665567"
TRAIN, VALID, SUBSET = 6494, 1131, 256
PHASES = ("source", "record", "fit", "emit", "seal", "result", "recount", "product")
FRAMES = ("intact", "exchanged", "typed")
INTERVENTIONS = ("direct", "erased", "translated")


def path(stage):
    if stage not in PHASES:
        raise ValueError("Unknown phase")
    return A / (stage + ".json")


def plan():
    return {
        str(A / "protocol.md"): fetch.PLAN,
        str(A / "method.md"): METHOD,
        str(A / "proof.json"): PROOF,
    }


def start(stage, *, gpu=False):
    begin = c.start()
    if int(c.cost(begin)["memory.max"]) > (20 if gpu else 8) << 30:
        raise RuntimeError("Check resource caps")
    if not gpu and os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise RuntimeError("Expected a CPU")
    if path(stage).exists():
        raise FileExistsError(stage)
    c.verify(plan())
    os.umask(0o077)
    W.mkdir(mode=0o700, exist_ok=True)
    if W.stat().st_mode & 0o077 or fetch.STORE.stat().st_mode & 0o077:
        raise ValueError("Restrict access to VizWiz materials")
    return begin


def bind(stage, *extra):
    return {
        **plan(),
        **c.common(),
        **c.pins(
            [R / (name + ".py") for name in ("__init__", "study", "fetch", stage)]
            + [
                fetch.SEAL,
                M / "answer_region.py",
                M / "reading_field.py",
                M / "reading.py",
                M / "shared_reader.py",
                M / "ink_writer.py",
                M / "prompt.py",
                M / "surface.py",
                *extra,
            ]
        ),
    }


def release(stage, start, bindings, **details):
    c.verify(bindings)
    digest = c.save(
        path(stage), dict(stage=stage, bindings=bindings, cost=c.cost(start), **details)
    )
    path(stage).chmod(0o644)
    print(stage, digest, round(c.cost(start)["wall_s"], 3), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("External seal required")
    obj = c.read(path(stage), pin)
    b = obj["bindings"]
    if obj["stage"] != stage or not plan().items() <= b.items():
        raise ValueError("Wrong phase")
    c.verify(b)
    return obj


def files(files):
    return {k: c.sha(W / k) for k in files}


def verify(files):
    for k, h in files.items():
        if Path(k).name != k:
            raise ValueError("Invalid address")
        c.check(W / k, h)


NET = [
    INK,
    "equisymbol/sightline_model.py",
    "equisymbol/sightline.py",
    "research/follow_ink/machine.py",
    M / "network.py",
    "equisymbol/visual_trace.py",
    "research/stream_runtime.py",
]


@contextmanager
def opened(meta, fit):
    from equisymbol import sightline_model as app
    from research.ink_prediction import study as old
    from research.follow_ink import machine

    earlier = old.read("fit-ink", fit)
    c.check(INK, earlier["weights"])
    first = machine.sample(0)
    start = machine.now()
    with app.opened("0", arm="ink") as reader:
        now = machine.now()
        base = machine.sample(0)
        if (
            reader.about["adapter_sha256"] != earlier["weights"]
            or reader.about["arm"] != "ink"
        ):
            raise ValueError("Wrong writer")
        meta.update(model=reader.about, load_s=now - start)
        yield reader
        torch.cuda.synchronize()
        last = machine.sample(0)
        meta.update(
            session_s=machine.now() - now,
            samples=[first, base, last],
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            session_j=machine.consumed(base, last),
            whole_board_j=machine.consumed(first, last),
        )
