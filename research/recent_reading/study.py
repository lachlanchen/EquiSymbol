"""Fixed receipts for the Chinese news comparison."""

from pathlib import Path
import os
from research.visual_dialogue import common as c

A = c.BASE / "recent-reading"
W = c.HOME / "recent-reading"
R = Path("research/recent_reading")
PLAN = "1602b32ecbeeff05b32f6e9fe3e6b7089ef218d3e5d6139057bea8ce0d6fb04d"
DUMP = "70ce7a0b130f78fa81ce996c7189b6a3a923d4c7977a2cee24e565239468ba59"
RELEASE = "4aee93217a988a6a1bee24ef2cd2a30f16f756eaf060f59d055a9820b273e376"
ARMS = ("original", "ink", "plane", "detail")
VISUAL = ("intact", "swap", "no_article", "no_question")
VIEWS = (*VISUAL, "type", "type_swap")
QA = "Answer the printed question with the shortest matching span in the passage. Output only the answer, as printed."
TYPED = "Answer the question with the shortest matching span in the passage. Output only the answer."
ORIGINALS = W / "originals"
XML = ORIGINALS / "zhwikinews-20261201-pages-articles.xml.bz2"
SUMS = ORIGINALS / "zhwikinews-20261201-sha1sums.txt"


def path(stage):
    return A / (stage + ".json")


def begin(stage, gpu=False):
    t = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 12) << 30
    if path(stage).exists():
        raise FileExistsError(stage)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    c.check(A / "protocol.md", PLAN)
    return t


def bind(*more):
    return c.common() | c.pins(
        [A / "protocol.md", R / "__init__.py", R / "study.py", *more]
    )


def read(stage, pin):
    if not pin:
        raise ValueError("Supply the external SHA-256 digest")
    out = c.read(path(stage), pin)
    assert out["stage"] == stage and out["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(out["bindings"])
    return out


def publish(stage, t, b, **values):
    c.verify(b)
    h = c.save(path(stage), dict(stage=stage, bindings=b, cost=c.cost(t), **values))
    print(stage, h, round(c.cost(t)["wall_s"], 3), flush=True)
