"""Resources and identities for a transfer across document collections."""

import os
from pathlib import Path
from research.novel_pages import study as prior
from research.visual_dialogue import common as c


A = c.BASE / "unseen-exams"
W = c.HOME / "unseen-exams"
R = Path("research/unseen_exams")
PLAN = "00cd59b13c52f0f2a372b66c6f13ba8a7067dc80d55d31bced77afda12c8e5fa"
RAW = W / "publisher"
HERE = prior.HERE / "data/evaluation/c3_m_development_v1"
SOURCE = W / "assignment"
KEYS = SOURCE / "references.jsonl.gz"
PAGES = SOURCE / "pages.jsonl.gz"
LEDGER = W / "emissions.jsonl.gz"
SEED = 1261229
GENRES = ("d", "m")
VIEWS = ("normal", "no_question", "no_passage")
ARMS = ("original", "plane", "mean", "tilt")
BLOCK = 16


def path(stage):
    return A / (stage + ".json")


def begin(stage, gpu=False):
    t = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 12) << 30
    c.check(A / "protocol.md", PLAN)
    if path(stage).exists():
        raise FileExistsError(path(stage))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    return t


def bind(*paths):
    return prior.bind(R / "__init__.py", R / "study.py", A / "protocol.md", *paths)


def read(stage, pin):
    if not pin:
        raise ValueError(stage)
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def publish(stage, start, bound, **more):
    c.verify(bound)
    assert bound[str(A / "protocol.md")] == PLAN
    h = c.save(
        path(stage), dict(stage=stage, cost=c.cost(start), bindings=bound, **more)
    )
    print(stage, h, round(c.cost(start)["wall_s"], 2), flush=True)
