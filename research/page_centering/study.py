"""Background for visual page choice. Never use the other live questions."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.ink_prediction import study as old
from research.page_search import study as base
from equisymbol.visual_dialogue import page_centering as center

A = c.BASE / "page-centering"
R = Path("research/page_centering")
W = c.HOME / "page-centering"
M = c.M / "page_centering.py"
LEAN = Path("research/formal/PageCentering.lean")
PLAN = "e1407ebf9b8327b258624a314226b9bdd34d66a12eb92bc65910b9c7d1f49058"
SOURCE = "2c9b5419378e6c555e31ce973ea182921f686d36460a70c6888c8e103900565c"
PANEL = "56aa288381c75f308ab15af19e91255b5885f5f426880cdd430bccb29a959258"
VERIFIED = "28a1c41a9b125921b86bf550320add8176df871019b36853eae622aea60793ea"
FAMILIES = base.FAMILIES
SEED = 1261205
WEIGHTS = center.MODEL / "centres.safetensors"
SAMPLES = W / "training_patches.safetensors"
RANK = W / "rank.jsonl.gz"
QUERIES = W / "queries.safetensors"
WRITING = W / "answers"
GRADES = W / "grades.jsonl.gz"


def path(name):
    return A / (name + ".json")


def begin(name, gpu=False):
    start = c.start()
    if os.getenv("CUDA_VISIBLE_DEVICES", "") not in (("0",) if gpu else ("", "-1")):
        raise RuntimeError("Unexpected accelerator assignment")
    if int(c.cost(start)["memory.max"]) > (20 if gpu else 12) << 30:
        raise RuntimeError("Unexpected memory limit")
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private storage only")
    c.check(A / "protocol.md", PLAN)
    return start


def bind(*more):
    return c.common() | c.pins(
        [
            A / "protocol.md",
            base.R / "study.py",
            base.M,
            M,
            R / "__init__.py",
            R / "study.py",
            old.R / "study.py",
            c.R / "prepare.py",
            "research/reading_field/study.py",
            *more,
        ]
    )


def read(name, pin):
    if not pin:
        raise ValueError("External SHA required")
    result = c.read(path(name), pin)
    assert (
        result["stage"] == name and result["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(result["bindings"])
    return result


def publish(name, start, bindings, **out):
    c.verify(bindings)
    digest = c.save(
        path(name), dict(stage=name, bindings=bindings, cost=c.cost(start), **out)
    )
    print(name, digest, round(c.cost(start)["wall_s"], 3), flush=True)
