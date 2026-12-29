"""Two fixed collections, one local-only record format."""

from pathlib import Path
import os
import numpy as np

from research.reading_library import study as b, editions as ed, questions
from research.reading_library.study import c, z as z

R = Path("research/reading_shelf")
A = c.BASE / "reading-shelf"
W = c.HOME / "reading-shelf"
RULE = "c72274c7a076cc401de905520d00bf4284a6c9b6255d0b71987f8081c694f60f"
SEED = 512074
MODES = ("native", "picture", "typed", "joint_picture", "joint_typed")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *inputs, gpu=False):
    c.check(A / "protocol.md", RULE)
    t, linked = ed.begin(
        "shelf-" + stage,
        A / "protocol.md",
        R / "__init__.py",
        R / "study.py",
        b.R / "questions.py",
        b.S / "shelf.py",
        b.S / "pages.py",
        *inputs,
        gpu=gpu,
    )
    assert not path(stage).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
    )
    return t, linked


def read(stage, key):
    assert key and len(key) == 64
    res = c.read(path(stage), key)
    assert res["stage"] == stage and res["bindings"][str(A / "protocol.md")] == RULE
    c.verify(res["bindings"])
    return res


def publish(stage, t, bindings, **data):
    c.verify(bindings)
    pin = c.save(
        path(stage), dict(stage=stage, bindings=bindings, cost=c.cost(t), **data)
    )
    read(stage, pin)
    print(stage, pin, flush=True)


def file(entry, name):
    return c.check(W / name, entry["files"][name])


def rows(entry, name):
    return c.consume(W / name, entry["files"][name])


def arrays(entry, name):
    with np.load(file(entry, name), allow_pickle=False) as src:
        return {k: src[k] for k in src.files}


def pack(name, **fields):
    assert fields and all(
        isinstance(x, np.ndarray) and x.dtype.kind in "uif" and np.isfinite(x).all()
        for x in fields.values()
    )
    pin = c.install(W / name, lambda f: np.savez(f, **fields))
    check = arrays(dict(files={name: pin}), name)
    assert check.keys() == fields.keys() and all(
        np.array_equal(check[k], v) for k, v in fields.items()
    )
    return pin


def books(pin):
    base = b.read("books", pin)
    packet = b.read("questions", base["questions"])
    inventory = b.read("editions", packet["editions"])
    tasks = list(b.rows(packet, questions.ASK))
    headings = list(b.rows(inventory, ed.HEADINGS))
    assert len(tasks) == 72 and len(headings) == 384 and inventory["pages"] == 5657
    cues = [r["question"] for r in tasks] + [r["head"] for r in headings]
    editions = [r["edition"] for r in tasks + headings]
    starts = {}
    start = 0
    for key in ed.ALL:
        n = inventory["books"][key]["pages"]
        assert n == base["volumes"][key]["pages"]
        starts[key] = (start, start + n)
        start += n
    assert start == 5657
    return base, starts, cues, editions


def timing(data, key="seconds"):
    samples = np.array([d[key] for d in data], np.float64)
    return dict(
        n=len(data),
        total=float(samples.sum()),
        median=float(np.median(samples)),
        p95=float(np.percentile(samples, 95)),
    )
