"""Shared addresses and integrity checks for the public edition."""

from pathlib import Path
import os
import cv2
import torch
from equisymbol.visual_dialogue import atlas_book
from research.visual_quotation import study as previous  # noqa: F401
from research.visual_dialogue import common as c

A = c.BASE / "unavailable-forms"
W = Path.home() / ".cache/equisymbol/unavailable-forms"
R = Path("research/unavailable_forms")
SEED = 1200459
PROTOCOL = "d3006ce8581e34be6f7daca955ecf0097287b1e776c387e414c4c08348e7075f"
REQUESTS = A / "questions.jsonl.gz"
GOALS = A / "goals.jsonl.gz"
LOG = A / "outputs.jsonl.gz"
FILES = W / "packets.zip"
RESULTS = A / "decisions.jsonl.gz"
PHASES = ("source", "issue", "result", "recount", "service")
TREE = {str(A / "protocol.md"): PROTOCOL, "docs/forms.html": atlas_book.PIN}
TREE |= {
    str(
        A / "pooled.md"
    ): "62e00bc849a409f787a8556abf7d3586f641202a1fbce136f2010152fceaae5f",
    str(
        A / "proof.json"
    ): "c75f151704c3f44397bb102082e8aa5624601883040e4c39465c23b4c13dfe56",
}
LANG = ("en", "zh")


def file(stage):
    if stage not in PHASES:
        raise ValueError(stage)
    return A / (stage + ".json")


def start(stage):
    os.umask(0o077)
    t = c.start()
    if int(c.cost(t)["memory.max"]) > 10 << 30 or file(stage).exists():
        raise RuntimeError("Resource or stage conflict")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    c.verify(TREE)
    W.mkdir(exist_ok=True, parents=True, mode=0o700)
    return t


def read(step, pin):
    if not isinstance(pin, str) or len(pin) != 64:
        raise ValueError("Supply an external file digest")
    d = c.read(file(step), pin)
    assert d["stage"] == step and TREE.items() <= d["bindings"].items()
    c.verify(d["bindings"])
    return d, d["bindings"] | {str(file(step)): pin}


def end(step, t, b, **kw):
    all_files = (
        b
        | TREE
        | c.pins(
            [
                R / "study.py",
                R / (step + ".py"),
                R / "__init__.py",
                c.M / "atlas_book.py",
                c.M / "volume.py",
                c.R / "common.py",
            ]
        )
    )
    c.verify(all_files)
    cost = c.cost(t)
    pin = c.save(file(step), dict(stage=step, bindings=all_files, cost=cost, **kw))
    print(step, pin, round(cost["wall_s"], 4), flush=True)
