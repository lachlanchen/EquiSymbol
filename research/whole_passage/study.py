"""Resources and identities for a two-print comparison."""

import os
from pathlib import Path
from research.novel_pages import study as prior
from research.visual_dialogue import common as c


A = c.BASE / "whole-passage"
W = c.HOME / "whole-passage"
R = Path("research/whole_passage")
PLAN = "7d6524f97d050d1a6d46bb93ca488d2c4acfff0597c93c98bbe7390001575698"
TRAIN = prior.HERE / "data/raw/bipar/Monolingual_ZH_train.json"
M = Path("equisymbol/visual_dialogue/complete_path.py")
FITS = ("mean", "tilt")
ARMS = ("plane", *FITS)
SOURCE = W / "data"
KEYS = SOURCE / "keys.jsonl.gz"
BOOK = SOURCE / "sources.jsonl.gz"
LESSONS = SOURCE / "lessons.jsonl.gz"
FRAMES = SOURCE / "sheets"
LEDGER = W / "records.jsonl.gz"
CHUNK = 32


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
