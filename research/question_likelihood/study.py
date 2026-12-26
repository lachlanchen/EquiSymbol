"""Registered cohort and custody of the question prediction experiment."""

import os
from pathlib import Path

from research.visual_dialogue import common as c
from research.ink_prediction import study as old
from research.page_search import study as base
from research.page_centering import study as centered

A = c.BASE / "question-likelihood"
R = Path("research/question_likelihood")
W = c.HOME / "question-likelihood"
M = c.M / "question_likelihood.py"
LEAN = Path("research/formal/QuestionLikelihood.lean")
PLAN = "1531e556dae5b4e3e6c52ad251d9f2fc84f2c079919a2556ffb974fe0f49448a"
PROOF = "a370111493b96fda96745417036d9ef7bf6b1010b56e9ea3ffae0c04dfec44ee"
THEORY = "0b42776815c33a5b09d211dcf59f0977d62c563e5a9140034fa5f27a32b36a22"
CHANNELS = "8953276a4ddbcd454a32f6115703c66a072ee67b443572c5147435f79d67a948"
PANEL = "c9a99571887c4a4be68da716c76b7797dd1f81a8a7f9843e2876b152e90c27d6"
HISTORY = "cfcad02a7ce257e9a955faffb4f17b7a3ee999d854c523ad9174122831a45f63"
RANK = W / "ranks.jsonl.gz"
GRADES = W / "grades.jsonl.gz"
WRITING = W / "answers"
STATE = W / "language.npz"
QUERIES = W / "training.jsonl.gz"
FAMILIES = base.FAMILIES


def path(name):
    return A / (name + ".json")


def begin(name, gpu=False):
    start = c.start()
    if os.getenv("CUDA_VISIBLE_DEVICES", "") not in (("0",) if gpu else ("", "-1")):
        raise RuntimeError("Unexpected accelerator")
    if int(c.cost(start)["memory.max"]) > (20 if gpu else 12) << 30:
        raise RuntimeError("Unexpected memory limit")
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private material")
    c.check(path("proof"), PROOF)
    c.check(A / "protocol.md", PLAN)
    c.check(A / "theory.md", THEORY)
    item = c.read(path("proof"), PROOF)["modules"][str(LEAN)]
    assert item["count"] == 8
    c.check(LEAN, item["source"])
    return start


def bind(*files):
    return c.common() | c.pins(
        [
            M,
            c.M / "compact_runs.py",
            LEAN,
            path("proof"),
            A / "protocol.md",
            A / "theory.md",
            R / "study.py",
            R / "__init__.py",
            centered.R / "study.py",
            base.R / "study.py",
            base.R / "write.py",
            old.R / "study.py",
            "research/reading_field/study.py",
            c.R / "prepare.py",
            *files,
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
    sig = c.save(
        path(name), dict(stage=name, bindings=bindings, cost=c.cost(start), **out)
    )
    print(name, sig, round(c.cost(start)["wall_s"], 3), flush=True)
