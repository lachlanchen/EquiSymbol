"""Independent receipts. Raw book contents are private."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.printed_language import study as earlier

A = c.BASE / "book-continuation"
W = c.HOME / "book-continuation"
R = Path("research/book_continuation")
PROTOCOL = "2074e9ea2297b4ca7e4ea9320bf3afc07e7da317ce1a310ac7b3acaeb59d11f1"
OLD = "76048753b52735d14c98f0d9e4eb8d751401fe8810e82eaaaebff517f6866c03"
WORKS = Path("../Books/resources/curated-books/chinese-classics")
ARCHIVE = earlier.PARENT / "data/visual_grammar/chinese_wikisource_public_domain.jsonl"
ARMS = earlier.ARMS
FACES = ("serif", "kai")
BLANK = "blank"


def path(name):
    return A / (name + ".json")


def begin(stage, gpu=False):
    t = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("-1", ""))
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 12) << 30
    if path(stage).exists():
        raise FileExistsError(path(stage))
    c.check(A / "protocol.md", PROTOCOL)
    W.mkdir(mode=0o700, exist_ok=True, parents=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Require private project directory")
    return t


def bind(*files):
    return c.common() | c.pins(
        [
            A / "protocol.md",
            R / "study.py",
            R / "__init__.py",
            earlier.R / "study.py",
            *files,
        ]
    )


def read(stage, sha):
    if not sha:
        raise ValueError("External lab digest required")
    report = c.read(path(stage), sha)
    assert (
        report["stage"] == stage
        and report["bindings"][str(A / "protocol.md")] == PROTOCOL
    )
    c.verify(report["bindings"])
    return report


def publish(stage, t, b, **out):
    c.verify(b)
    h = c.save(path(stage), dict(stage=stage, bindings=b, cost=c.cost(t), **out))
    print(stage, h, round(c.cost(t)["wall_s"], 3), flush=True)
