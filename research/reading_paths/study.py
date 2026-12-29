from pathlib import Path
import os
import numpy as np
from research.reading_library import study as b, editions as ed
from research.visual_dialogue import common as c

R = Path("research/reading_paths")
S = b.S
A = c.BASE / "reading-paths"
W = c.HOME / "reading-paths"
PLAN = "d187371568345f1615e81d6409b9a2b16ac5eea48523de47941146a6709778e1"
BOOKS = "e4eec3418066bbd96cdb84d358690d7aecd5bc8d4b827ede87a6c10d476467e5"
QUESTIONS = "552bc9d76e9ed506fa1211ca220a96619faefdbe9062982c5686086b5d8762cb"
VOLUMES = "440b9cd653e0b4145ef6f595c513af413ab2cd0c778a33b57a9750f059d456b0"
PRIOR = "f7427a09453526f1840a154a376cad9d3fc69ee505688dbbc7f5dad9827a8759"
SEED = 512103
ORDERED = ("chain", "rigid", "leading", "single")
METHODS = ORDERED + (
    "full",
    "bigram",
    "picture",
    "typed",
    "joint_picture",
    "joint_typed",
)
ALL = ed.ALL


def path(stage):
    return A / (stage + ".json")


def begin(stage, *paths, gpu=False):
    start = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(start)["memory.max"]) <= (20 if gpu else 11) << 30
    if path(stage).exists():
        raise FileExistsError(path(stage))
    W.mkdir(exist_ok=True, parents=True, mode=0o700)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and not W.stat().st_mode & 0o077
    )
    c.check(A / "protocol.md", PLAN)
    c.check(b.path("book-result"), PRIOR)
    return start, c.common() | c.pins(
        (
            R / "__init__.py",
            R / "study.py",
            A / "protocol.md",
            b.path("book-result"),
            b.R / "editions.py",
            b.R / "study.py",
            *paths,
        )
    )


def publish(stage, start, bind, **fields):
    c.verify(bind)
    print(
        stage,
        c.save(
            path(stage), dict(stage=stage, bindings=bind, cost=c.cost(start), **fields)
        ),
        flush=True,
    )


def read(stage, pin):
    item = c.read(path(stage), pin)
    c.verify(item["bindings"])
    assert item["stage"] == stage and item["bindings"][str(A / "protocol.md")] == PLAN
    return item


def file(meta, k):
    return c.check(W / k, meta["files"][k])


def rows(meta, k):
    return list(c.consume(W / k, meta["files"][k]))


def archive(key, **kw):
    return c.install(W / key, lambda out: np.savez_compressed(out, **kw))


def arrays(meta, k):
    with np.load(file(meta, k), allow_pickle=False) as f:
        return {k: f[k] for k in f}
