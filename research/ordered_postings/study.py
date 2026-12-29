"""Keep trained models, directories, questions and comparison scores fixed."""

from pathlib import Path
from time import perf_counter
import numpy as np
from equisymbol.document_eye import index as ix, library
from research.reading_shelf import study as v
from research.reading_shelf.study import b, c, z as z


R = Path("research/ordered_postings")
A = c.BASE / "ordered-postings"
W = c.HOME / "ordered-postings"
PLAN = "21c56a060c5d2c80d5e142c9e2d7e336c8a2dfbd20c61faa2fbcba6fca2116d6"
METHODS = ("portable", "merged")


def path(key):
    return A / (key + ".json")


def begin(stage, *files, gpu=False):
    c.check(A / "protocol.md", PLAN)
    t, bound = v.begin(
        "postings-" + stage,
        A / "protocol.md",
        R / "study.py",
        R / "__init__.py",
        R / (stage + ".py"),
        b.S / "postings.py",
        b.S / "postings.cpp",
        b.S / "library.py",
        b.S / "books.py",
        "tests/test_ordered_postings.py",
        *files,
        gpu=gpu,
    )
    assert not path(stage).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not W.is_symlink() and (W.stat().st_mode & 0o077) == 0
    return t, bound


def time(directory, marks, models):
    t = perf_counter()
    s, ranking, work = library.find(directory, marks, models, "full")
    return s, ranking, work, perf_counter() - t


def difference(x, y):
    assert x.shape == y.shape
    delta = float(np.abs(x - y).max())
    if not delta < 1e-9:
        raise ArithmeticError("Changed scores")
    return delta


def verify(x, y):
    delta = difference(x, y)
    a, b = ix.rank(x), ix.rank(y)
    assert np.array_equal(a, b)
    assert np.array_equal(x[a[1:]] == x[a[:-1]], y[b[1:]] == y[b[:-1]])
    return delta


def finish(stage, t, bound, **info):
    c.verify(bound)
    pin = c.save(path(stage), dict(stage=stage, bindings=bound, cost=c.cost(t), **info))
    c.read(path(stage), pin)
    print(stage, pin, flush=True)


def timing(data):
    return dict(
        n=len(data),
        total=sum(data),
        median=float(np.median(data)),
        p95=float(np.percentile(data, 95)),
    )


def compare(first, second):
    assert len(first) == len(second) > 0
    a, b = timing(first), timing(second)
    return dict(
        portable=a,
        merged=b,
        ratio=a["median"] / b["median"],
        paired=float(np.median(np.array(first) / second)),
    )
