"""Explicit source, admission, training and local derivative records."""

from pathlib import Path
import os
from research.ink_span import study as old
from research.visual_dialogue import common as c
from research.reading_navigation import study as nav  # noqa: F401
from research.press_test import cmrc

A = c.BASE / "reading-refocus"
W = c.HOME / "reading-refocus"
R = Path("research/reading_refocus")
PLAN = "f8c3cefe5efb504063338340f542f8c4a899002b4923f0824352d44c0b2d2a1f"
SCANNER = "ea9ebf266c2b2185d7bd2aa4265067195f61894b53e99dfcc3a55b39071e84a8"
LESSONS = "afc2cf61bc4b3be20a2a1e9f275a0ad7c7848c8616fdcc8a35951a5b6b84830f"
QUESTIONS = "a6bcc4320de33937839c6079b1c26723ecd119547458515536acc842727a8c90"
FORMS = ("grid", "serif", "jpeg")
ARMS = ("labels", "partner", "focus")
SEEDS = (512241, 512242)
TRAINED = tuple(arm + str(i) for i in (1, 2) for arm in ARMS)
SIZE = 24
LINES = 48
STEPS = 8192
ROWS = "strips.npy"
FACES = "plant.npz"
CORE = [
    old.R / "study.py",
    old.S / "eye.py",
    old.R / "optics.py",
    old.file("scan"),
    old.file("alphabet"),
    "equisymbol/leaf/__init__.py",
    "equisymbol/ink_span/answer.py",
    "equisymbol/leaf/release.py",
    "research/train_stream_corpus.py",
    "research/named_drawings/study.py",
]


def path(name):
    return A / (name + ".json")


def begin(stage, *parts, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    cost = c.cost(t)
    assert int(cost["memory.max"]) <= (16 if gpu else 11) << 30
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and os.getuid() == W.stat().st_uid
        and not W.stat().st_mode & 0o077
    )
    return t, c.common() | c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            R / "study.py",
            R / "__init__.py",
            *CORE,
            *parts,
        ]
    )


def read(name, pin):
    d = c.read(path(name), pin)
    assert d["stage"] == name and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def publish(stage, t, b, **details):
    c.verify(b)
    pin = c.save(path(stage), dict(stage=stage, bindings=b, cost=c.cost(t), **details))
    read(stage, pin)
    print(stage, pin, flush=True)


def condition(review):
    with cmrc.edition() as q:
        check = q.read("review", review)
        data = q.read("result", check["result"])
        assert (
            check["verified"] and check["articles"] == 96 and check["questions"] == 192
        )
        assert data["decision"] == check["decision"] and data["source"] == QUESTIONS
        shortage = any(
            10 * meta["present"] < 9 * meta["first_marks"]
            for k, meta in data["summary"].items()
            if k in ("transfer/serif", "transfer/jpeg")
        )
        if not (check["decision"]["alignment"] or shortage):
            raise ValueError("No verified optical deficit")
        return dict(
            follow_up=check["decision"],
            second_body_missing=shortage,
            result=check["result"],
            review=review,
        )


def sources():
    scanner = old.load("scan", SCANNER)
    shapes = old.load("alphabet", scanner["alphabet"])
    assert shapes["n"] == scanner["n"] == 7900 and scanner["passed"]
    c.check(old.EYE, scanner["state"])
    return scanner, shapes


def board(initial):
    out = old.measure(initial)
    assert out["allocated"] < (18 << 30)
    return out


def asset(meta, name):
    return c.check(W / name, meta["files"][name])
