"""Shared limits, input checks and private paths for execution comparisons."""

from pathlib import Path
from research.whole_intervals import study as w
from research.whole_intervals.study import s, c

A = c.BASE / "late-cuts"
W = c.HOME / "late-cuts"
R = Path("research/late_cuts")
RULE = "ec47fb572af7a87d2fc53fef2ff5bad6d80f1f83e6a19f48af5b4ab3ff5a5904"
OLD = "12f0d29428c79903daf2060f29e23e40628fb8a2f0a08088d98f6be2e4e8ffd6"
SPEED = Path("equisymbol/late_cuts.py")


def path(k):
    return A / (k + ".json")


def begin(k, *sources, gpu=False):
    assert not path(k).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    c.check(A / "protocol.md", RULE)
    return s.begin(
        "late-" + k,
        R / "study.py",
        R / "__init__.py",
        A / "protocol.md",
        w.R / "study.py",
        w.path("whole"),
        w.path("course"),
        *(
            s.S / name
            for name in (
                "answer.py",
                "eye.py",
                "interval.py",
                "camera.py",
                "context.py",
            )
        ),
        s.EYE,
        *sources,
        gpu=gpu,
    )


def check(k, h):
    d = c.read(path(k), h)
    assert d["stage"] == k and d["bindings"][str(A / "protocol.md")] == RULE
    c.verify(d["bindings"])
    return d


def release(k, t, b, **kw):
    c.verify(b)
    print(
        k, c.save(path(k), dict(stage=k, cost=c.cost(t), bindings=b, **kw)), flush=True
    )


def load(pin):
    from equisymbol.ink_span import answer

    d = w.read("whole", pin)
    roster = w.read("course", d["course"])
    assert roster["scan"] == w.OPTICS
    scan = s.load("scan", roster["scan"])
    return answer.Model.restore(
        s.EYE, scan["state"], w.W / "whole.safetensors", d["state"], "cuda"
    ), roster
