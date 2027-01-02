"""One same-input desktop trial in the deployed environment."""

from pathlib import Path
import os
import shutil
from research.visual_dialogue import common as c

R = Path("research/number_binding")
W = c.HOME / "number-binding"
A = c.BASE / "number-binding"
PLAN = "4557bb01e48c5c6c104e089ac69a883f0daf6dde0c22222b1f74d4e269239df6"
PAPER = "6216ec55dbc87b04f3fd9d6d87c486ad53f7780721f223e34832141aaa031a2a"
ACTIVE = "20cb86878027487a43a2fd329b45e16d486a3042e16f6be014bfeb9288b99db2"
EARLY = c.BASE / "paper-caption" / "result.json"
INSTALLED = c.BASE / "field-studio" / "installed.json"
PANEL = "panel.jsonl.gz"
TASKS = "jobs.jsonl"
RECORDS = "answers.jsonl.gz"
STREAMS = "replies.zip"
SEL = 30270631


def begin(key, prior=None, pin=None):
    t = c.start()
    os.umask(0o077)
    assert len(os.sched_getaffinity(0)) == 1 and int(c.cost(t)["memory.max"]) <= 5 << 30
    assert not (A / (key + ".json")).exists()
    W.mkdir(exist_ok=True, mode=0o700)
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    deps = [
        c.check(A / "protocol.md", PLAN),
        c.check(EARLY, PAPER),
        c.check(INSTALLED, ACTIVE),
        *[
            R / k
            for k in ("__init__.py", "study.py", "panel.py", "emit.py", "score.py")
        ],
        "research/visual_dialogue/common.py",
        "research/open_reading/corpus.py",
        "research/paper_caption/read.py",
        "research/field_batches/launch.py",
        "equisymbol/paired_stream.py",
        "equisymbol/field_studio/batch.py",
        "tests/test_number_binding.py",
        "tools/field_edition.py",
        "tools/ilm-field-studio",
    ]
    parent = None
    if prior:
        p = A / (prior + ".json")
        parent = c.read(p, pin)
        c.verify(parent["bindings"])
        assert parent["verified"] and parent["stage"] == prior
        deps.append(p)
        for name, v in parent["files"].items():
            c.check(W / name, v)
    return t, c.pins(deps), parent


def close(key, t, b, files, **kw):
    c.verify(b)
    used = c.cost(t)
    size = sum(i.stat().st_size for i in W.rglob("*") if i.is_file())
    assert size < 2 << 30 and used["memory.swap.peak"] == "0"
    assert shutil.disk_usage(".").free > 48 << 30 and used["wall_s"] < (
        3600 if key == "emit" else 1200
    )
    print(
        key,
        c.save(
            A / (key + ".json"),
            dict(
                verified=True,
                stage=key,
                bindings=b,
                cost=used,
                files=files,
                storage=size,
                **kw,
            ),
        ),
        flush=True,
    )
