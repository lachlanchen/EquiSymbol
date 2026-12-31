"""Single-owner access to private training and frozen test artifacts."""

from __future__ import annotations
from pathlib import Path
import os
from research.visual_dialogue import common as c

NAME = "ink-confidence"
LOCAL = c.HOME / NAME
PUB = c.BASE / NAME
HERE = Path("research/ink_confidence")
CODE = Path("equisymbol/ink_confidence.py")
PLAN = "4d055b12d7c0b624b10daa9c047bb02bef9cb4e7458cd1cd987cf64e5cb7198c"
TRAIN = "0f3ee211336b715172c28894caadda73aacacb0ea3e7b2b2f9f1524086788271"
OPTICAL = "c0da0c1a9e8faf6ac7decab18356630c150d421fd364b2eee46e50fc25814627"
VAL = "2730d05fb3362aaf765c6f0a2dfdc7b7263df7b9a3536f867678ebb3c16c7b10"
CAMERAS = "81ed3af10ff20227ee35b52f559621ad67e9a9981f781d4d33ab6e71b0646dc6"
RELEASE = "59d55b2f1daef55f7fdc0238b862979f2e657b501651a057e9bb4be04208c97a"
PAGE = "f5d6c028b4362f286f75af9a8726e4b51f4e8af824aaa7afd7d380bc212fb7aa"
READ = "395a2c16680c14a834e0cbe3c0c88cdcba0ff6ad577bad2dd902f0c88cef4741"
GRADE = "7b6685ed1d41f7abc18f3f4309cff770563fb0dae945a60b0fcf50b44a5ae098"
WARM = "e67f4583641942853739c2c60e569fa98c00477d66db515d179f4f3f02e76e41"


def path(stage):
    return PUB / (stage + ".json")


def begin(stage, *paths, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert int(c.cost(t)["memory.max"]) <= (16 if gpu else 10) << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert not path(stage).exists()
    LOCAL.mkdir(parents=True, mode=0o700, exist_ok=True)
    assert (
        not LOCAL.is_symlink()
        and LOCAL.stat().st_uid == os.getuid()
        and LOCAL.stat().st_mode & 0o077 == 0
    )
    return t, c.pins(
        [
            c.check(PUB / "protocol.md", PLAN),
            HERE / "study.py",
            HERE / (stage + ".py"),
            "research/visual_dialogue/common.py",
            *paths,
        ]
    )


def end(stage, t, bindings, files=(), **values):
    c.verify(bindings)
    info = c.cost(t)
    assert info["memory.swap.peak"] == "0" and info["wall_s"] < 5400
    total = sum(p.stat().st_size for p in LOCAL.rglob("*") if p.is_file())
    assert total < 2 << 30
    saved = {p.name: c.sha(p) for p in files}
    assert all(p.parent == LOCAL for p in files) and len(saved) == len(files)
    h = c.save(
        path(stage),
        dict(
            verified=True,
            study=NAME,
            stage=stage,
            cost=info,
            bindings=bindings,
            storage=total,
            files=saved,
            **values,
        ),
    )
    print(stage, h, flush=True)


def read(stage, pin):
    assert pin
    x = c.read(path(stage), pin)
    assert x["study"] == NAME and x["stage"] == stage and x["verified"]
    c.verify(x["bindings"])
    for k, v in x["files"].items():
        assert Path(k).name == k
        c.check(LOCAL / k, v)
    return x


def rows(doc, path):
    assert path.parent == LOCAL
    return c.consume(path, doc["files"][path.name])
