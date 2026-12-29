"""Account for both original books. Source queries and cuts stay private."""

from pathlib import Path
import os

from research.reading_library import editions as ed
from research.visual_dialogue import common as c

A = c.BASE / "book-history"
W = c.HOME / "book-history"
R = Path("research/book_history")
S = Path("equisymbol/document_eye")
V = Path("equisymbol/visual_dialogue")
BOOKS = ("evolution-2", "evolution-supplement")
PLAN = "bcd876458d34b5890272c23f4b9987ff7689f66132ce009b6dfaafb9e2d566f9"
N = 48
SEED = 512099


def path(stage):
    return A / (stage + ".json")


def begin(stage, *sources, gpu=False):
    start = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(start)["memory.max"]) <= (20 if gpu else 11) << 30
    if path(stage).exists():
        raise FileExistsError(path(stage))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    c.check(A / "protocol.md", PLAN)
    return start, c.common() | c.pins(
        (
            A / "protocol.md",
            R / "study.py",
            R / "__init__.py",
            ed.b.R / "editions.py",
            *sources,
        )
    )


def publish(stage, tick, bind, **fields):
    c.verify(bind)
    print(
        stage,
        c.save(
            path(stage), dict(stage=stage, cost=c.cost(tick), bindings=bind, **fields)
        ),
        flush=True,
    )


def read(stage, pin):
    item = c.read(path(stage), pin)
    assert item["stage"] == stage and item["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(item["bindings"])
    return item


def file(item, k):
    return c.check(W / k, item["files"][k])


def seal(*files):
    return {k: c.sha(W / k) for k in files}
