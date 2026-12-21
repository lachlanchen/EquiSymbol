"""Reproducible single-card test of continued learning from original chart pictures."""

from contextlib import contextmanager
import os
from pathlib import Path

from research.visual_dialogue import common as c

A = c.BASE / "visual-lessons"
R = Path("research/visual_lessons")
W = c.HOME / "visual-lessons"
TRIAL = W / "reader"
PUBLISH = Path("models/glyph-stream/visual-lessons")
POWER = "0e6d5da8d98775f6a58ad2455d1db958768872ab7d8c25d47704dacafca23f4c"
PROTOCOL = "9f57681b9257a51cc61b35fc71c1b0fcb691ebdc0745668390adfbb2e86b814e"
ASSETS = Path("evidence/multimodal/assets.json")
EDITION = "3126c8479e515f6164aa36c6cb05c298a4f35b0a17f27671dc3cdcaf2d36c936"
PRIOR = "ef1553d4041d16b0c874f538d7bd4ff271fdeeabce588fe209876d8464fe3e96"
SEED = 1200418
COUNT = 2048
VAL = 960
RECHECK = 256
STEPS_FIRST = 4
CASES = ("chart", "scene")
UPDATES = ("continued", "power")
ARMS = ("original", "ink", *UPDATES)
SCENE = ("ink", *UPDATES)
WEIGHTS = {"continued": PUBLISH, "power": PUBLISH.with_name("visual-lessons-power")}
PRIVATE = {"continued": TRIAL, "power": W / "reader-power"}


def phase(arm, step):
    if arm not in UPDATES:
        raise ValueError("Unknown scoring rule")
    return step if arm == "continued" else step + "-power"


VIEWS = ("photograph", "typed", "exchanged")
ALL = VAL * len(ARMS) * len(VIEWS) + RECHECK * len(SCENE) * 2
LEARN = [
    c.M / f"{k}.py"
    for k in (
        "lesson",
        "lesson_data",
        "lesson_state",
        "lesson_training",
        "ink_prediction",
        "proper_prediction",
    )
]
APP = Path("equisymbol/train_sightline.py")
CHECKOUT = Path("sightline-model-files.txt")


def path(stage):
    return A / (stage + ".json")


def enter(stage, *, gpu=False):
    t = c.start()
    c.check(A / "protocol.md", PROTOCOL)
    c.check(A / "power.md", POWER)
    if path(stage).exists():
        raise FileExistsError(path(stage))
    if int(c.cost(t)["memory.max"]) > (20 if gpu else 8) << 30:
        raise RuntimeError("Memory allowance changed")
    if gpu and os.getenv("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Check the physical device")
    if not gpu and os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise RuntimeError("Expected a CPU job")
    return t


def bind(*extra):
    c.check(A / "protocol.md", PROTOCOL)
    c.check(A / "power.md", POWER)
    return c.common() | c.pins(
        [A / "protocol.md", A / "power.md", R / "study.py", R / "__init__.py", *extra]
    )


def publish(stage, t, bindings, **info):
    c.verify(bindings)
    sha = c.save(
        path(stage), dict(stage=stage, bindings=bindings, cost=c.cost(t), **info)
    )
    print(stage, sha, c.cost(t)["wall_s"], flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("Use the externally verified file digest")
    item = c.read(path(stage), pin)
    if item["stage"] != stage or item["bindings"][str(A / "protocol.md")] != PROTOCOL:
        raise ValueError("Wrong protocol or stage")
    if item["bindings"].get(str(A / "power.md")) != POWER:
        raise ValueError("Missing score comparison")
    c.verify(item["bindings"])
    return item


def checkout():
    from research.sightline import checkout

    return checkout.list_files(CHECKOUT.read_text())


def shards(split):
    if split not in ("train", "val"):
        raise ValueError("Access only to ChartQA fit and validation")
    chart = c.read(ASSETS, EDITION)["chart"]
    assert chart["revision"] == "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5"
    chosen = {}
    for row in chart["files"]:
        name = Path(row["file"]).name
        if name.startswith(split + "-"):
            file = c.ML / "chart" / name
            assert file.stat().st_size == row["bytes"]
            chosen[file] = row["sha256"]
    if len(chosen) != {"train": 3, "val": 1}[split]:
        raise ValueError("Missing ChartQA shards")
    c.verify(chosen)
    return sorted(chosen)


@contextmanager
def loaded(stats):
    from equisymbol import sightline
    from research.follow_ink import machine
    import torch
    from time import perf_counter

    if os.getenv("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("GPU allocation changed")
    a = machine.sample(0)
    start = perf_counter()
    with sightline.opened("0") as base:
        stats.update(
            load_s=machine.now() - start,
            backbone=base.about,
            device=torch.cuda.get_device_name(),
        )
        yield base
        stats.update(
            including_load_s=machine.now() - start,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
    b = machine.sample(0)
    stats.update(samples=[a, b], board_j=machine.consumed(a, b))


def jobs():
    for task in CASES:
        for arm in SCENE if task == "scene" else ARMS:
            for view in VIEWS[:2] if task == "scene" else VIEWS:
                yield task, arm, view
