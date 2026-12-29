"""Private responses and inputs are bound by aggregate public records."""

from pathlib import Path
import os

from research.printed_fields import study as base
from research.printed_fields.study import c

PLAN = "a73044310f07f2f9449f16ea7dd383ca8c19aa4dc08b0cb26a7c78da7f5b7d55"
SOURCE = "97a7837bf473318d8bb0c5eb51a798384b2a3d4e57255623aa2278a4611a912c"
CHECK = "1ab9dd98a2e7d641221e26db911c45f807517e10132148f04cc249bd59311a9f"
R = Path("research/open_fields")
A, W = c.BASE / "open-fields", c.HOME / "open-fields"
NAMES = base.NAMES
FORM = ("normal", "other")
GROUP = ("real", "other_book", "near")
METHOD = ("agreement", "edit", "unique")
KEY = "reference.gz"
QUESTIONS = "questions.gz"
PICTURES = "pictures.zip"
ANSWERS = "decisions.gz"
PIXELS = "answers.zip"


def path(stage):
    return A / (stage + ".json")


def open_stage(stage, *files):
    tick = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    assert int(c.cost(tick)["memory.max"]) <= 11 << 30
    assert tuple(NAMES) == ("ayto", "jin-root", "jin-affix")
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private working directory required")
    if path(stage).exists():
        raise FileExistsError(stage)
    c.check(A / "protocol.md", PLAN)
    return tick, c.common() | c.pins(
        [
            A / "protocol.md",
            R / "study.py",
            R / "__init__.py",
            base.R / "study.py",
            *files,
        ]
    )


def publish(stage, t, bindings, **metrics):
    c.verify(bindings)
    state = dict(stage=stage, cost=c.cost(t), bindings=bindings, **metrics)
    print(stage, c.save(path(stage), state), flush=True)


def get(stage, pin):
    state = c.read(path(stage), pin)
    assert state["stage"] == stage and state["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(state["bindings"])
    return state


def private(state, name):
    return c.check(W / name, state["files"][name])


def rows(state, name):
    return list(c.consume(W / name, state["files"][name]))
