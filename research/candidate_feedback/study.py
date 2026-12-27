"""All fits see only the earlier authenticated training course."""

from pathlib import Path
from research.branch_reading import study as b
from research.branch_reading.study import c, s, old

A = c.BASE / "candidate-feedback"
W = c.HOME / "candidate-feedback"
R = Path("research/candidate_feedback")
S = Path("equisymbol/candidate_feedback")
RULE = "7581ac697e5e8bd9279fc1f3f7a1be3e409255b90b6ef6c423287a9ac5702251"
COURSE = "bbac981c15c3ea14659e351ff743420b109f2070d8e67938de7169fe45a79636"
PREVIOUS = "d2b8029bcfb284ae3aa746fcbd80fa3febdabed074ec832d5ae71f301d017dc5"
FULL = "69bb220a3ed9f2746e11501b805a962afc0e8e0acd69f10cb1edf63838bbd9bf"
SHARED = "8e56ae57954515319d8ed6e313725723f37d5efec9a62178e9759c3eb948d61d"
LOGI = "a72a23160c9e12e15ea8c13e57af5032a7c37157573ebdd7e7c8e0ad34aef780"
SEED = 512053
FITS = ("open", "relay", "predict")
READERS = ("full", "shared", *FITS)
ARMS = (*READERS, "silent", "no_question", "no_passage", "reverse")


def path(key):
    return A / (key + ".json")


def begin(key, *files, gpu=False):
    assert not path(key).exists()
    W.mkdir(mode=0o700, exist_ok=True, parents=True)
    if W.is_symlink() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    return s.begin(
        "feedback-" + key,
        c.check(A / "protocol.md", RULE),
        R / "study.py",
        R / "__init__.py",
        S / "__init__.py",
        b.R / "study.py",
        old.R / "study.py",
        *files,
        gpu=gpu,
    )


def read(key, pin):
    info = c.read(path(key), pin)
    assert (
        len(pin) == 64
        and info["stage"] == key
        and info["bindings"][str(A / "protocol.md")] == RULE
    )
    c.verify(info["bindings"])
    return info


def emit(key, start, bindings, **kw):
    c.verify(bindings)
    print(
        key,
        c.save(path(key), dict(stage=key, bindings=bindings, cost=c.cost(start), **kw)),
        flush=True,
    )


def model_files():
    return [
        *b.model_files(),
        b.R / "fit.py",
        b.R / "course.py",
        b.path("course"),
        b.path("full"),
        b.path("shared"),
        b.path("recount"),
        s.R / "fit.py",
        old.R / "events.py",
        s.file("scan"),
        S / "network.py",
    ]


def previous():
    assert b.read("recount", PREVIOUS)["confirmed"]
    return b.read("course", COURSE), b.read("full", FULL), b.read("shared", SHARED)
