"""Conditions for one fixed print comparison."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.twin_print import study as base

A = c.BASE / "novel-pages"
W = c.HOME / "novel-pages"
R = Path("research/novel_pages")
NETWORK = c.M / "answer_extent.py"
PLAN = "27f88a531698b9b25f9c20a33123e90d4a2ea454dcf2f4de882326fea5729780"
SOURCE = "01bbc3bc20b6d56ec33054a1aebc5c53d02848b2d115d51f3f8eaf7b58918378"
OLD = {
    "train": "0bae5c234d8cd7768b66902c0077c9dbbb7628e1272d483cb41f327169bb2c88",
    "valid": "9fbae513fc9bae94860e2afd289d03e341d4bdf6f41d9b038ee61947ac60abfe",
}
ROTATION = "08793bb3eb8a31e4e5740515ca3709392fd50e9d95c8a51549bdd5f5cf45ddc2"
MODES = {
    "original": ("raw_original", "flow_original"),
    "plane": ("raw_plane", "flow_plane", "shortest", "no_question", "no_passage"),
}
ALL = MODES["original"] + MODES["plane"]
HERE = base.PARENT
TRIAL = W / "Monolingual_ZH_test.json"
QUESTIONS = W / "assignment.jsonl.gz"
GOLD = W / "gold.jsonl.gz"
PAGES = W / "print"
LEDGER = W / "readings.jsonl.gz"
SEED = 1261227
PART = 16


def path(key):
    return A / (key + ".json")


def bind(*files):
    return base.bind(
        R / "__init__.py",
        R / "study.py",
        A / "protocol.md",
        c.M / "page_phase.py",
        "research/twin_print/draw.py",
        NETWORK,
        *files,
    )


def begin(key, gpu=False):
    tick = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(tick)["memory.max"]) <= (20 if gpu else 12) << 30
    c.check(A / "protocol.md", PLAN)
    if path(key).exists():
        raise FileExistsError(path(key))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private reader records required")
    return tick


def read(key, pin):
    if not pin:
        raise ValueError("Need an external receipt")
    row = c.read(path(key), pin)
    assert row["stage"] == key and row["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(row["bindings"])
    return row


def publish(name, tick, bound, **extra):
    c.verify(bound)
    token = c.save(
        path(name), dict(stage=name, cost=c.cost(tick), bindings=bound, **extra)
    )
    print(name, token, round(c.cost(tick)["wall_s"], 3), flush=True)
