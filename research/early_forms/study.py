"""Small controlled estimation. All openings stay at the workstation."""

import os
from pathlib import Path

from research.book_history import study as h
from research.history_inquiry import study as q
from research.visual_dialogue import common as c

A = c.BASE / "early-forms"
W = c.HOME / "early-forms"
R = Path("research/early_forms")
S = h.S
PLAN = "5e32d0dc5f2d1b7abfafbba1f53ce71ffebb561e2c5809596d2109a579314b5c"
FIRST = "5b1ffd0544804acf872a98b0626029607f0839b9dedd3723105f2801405b87f5"
SECOND = "812ba176333124f209128242f056ee22cfc8594144f110e81459a0ba742946c9"
INDEX = "f06419a0135c0c3e36b5de5651b837d9f1ff7b1a6e1a4fbd694cd164b495ce13"
TRAIN = "training.json"
PANELS = "panels.json"
MODEL = "model.json"
STUDY = "fit.npz"
MARKS = "predictions.gz"
MEDIA = "objects.zip"
CELLS = "laws.npy"
GRADES = "scores.gz"
TRIALS = ("initial", "replication")
METHODS = ("student", "shuffle", "column", "bank", "uniform", "exchanged", "full")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *sources):
    import cv2
    import torch

    tick = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    assert int(c.cost(tick)["memory.max"]) <= 11 << 30
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if path(stage).exists():
        raise FileExistsError(path(stage))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    bind = c.common() | c.pins(
        (
            c.check(A / "protocol.md", PLAN),
            R / "__init__.py",
            R / "study.py",
            S / "earlier.py",
            S / "history.py",
            S / "plate_index.py",
            S / "runtime.py",
            S / "pages.py",
            h.V / "print_run.py",
            h.V / "reading.py",
            "equisymbol/visible_reply.py",
            "radial/stream_column.py",
            "radial/stream_open_sign.py",
            "radial/stream_example_bank.py",
            h.R / "study.py",
            q.R / "study.py",
            *sources,
        )
    )
    return tick, bind


def publish(stage, tick, bind, files=(), **metrics):
    c.verify(bind)
    out = dict(
        stage=stage,
        bindings=bind,
        files={k: c.sha(W / k) for k in files},
        cost=c.cost(tick),
        **metrics,
    )
    print(stage, c.save(path(stage), out), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("An external digest is required")
    r = c.read(path(stage), pin)
    assert r["stage"] == stage and r["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(r["bindings"])
    return r


def file(r, key):
    return c.check(W / key, r["files"][key])


def rotation(groups):
    out = [None] * len(groups)
    for group in dict.fromkeys(groups):
        entries = [i for i, g in enumerate(groups) if g == group]
        assert len(entries) > 1
        for a, b in zip(entries, entries[1:] + entries[:1]):
            out[a] = b
    assert sorted(out) == list(range(len(out))) and all(
        i != v for i, v in enumerate(out)
    )
    return out
