"""A matched intervention on the role reader, with private pages and releases."""

from pathlib import Path
import os
from research.detector_transfer import study as prev
from research.detector_transfer.study import c, old as old

A = c.BASE / "hidden-line"
W = c.HOME / "hidden-line"
R = Path("research/hidden_line")
PLAN = "ff3da9e0f7f0bc1a7efa2538483fd2ecaea490a84845fa280ac092de9cbdb2c2"
OBS = "0b1a0f9b0227ca11b24ffd20b56e808a37fd6ffa259e68bbf50884110ca57f65"
BASE = "33e9e33ae9f8c5fda65733411584be341552567c5016396eff7d78af135c4d56"
PUBLISHED = "be178e4ebab7a3c0852f9c704fc0a901bff8daa2071460f78e0219bccb195e97"
RECOUNT = "90a115646e887ed9812b18a1472de8e57a8f3990206e18581addc4bebe86a96a"
FIT = ("plain", "other", "matched")
READ = (*FIT, "outside")
REF = "target.npy"
MARKS = "return.gz"
PACKETS = "witnesses.zip"
GRADES = "scores.gz"
TOTAL = 6_065_637
SEED = 512233
FRACTION = 0.31


def path(stage):
    return A / (stage + ".json")


def begin(stage, *sources, gpu=False):
    tick = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(tick)["memory.max"]) <= 11 << 30
    if path(stage).exists():
        raise FileExistsError(path(stage))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not W.is_symlink() and not W.stat().st_mode & 0o077
    b = prev.bind(
        c.check(A / "protocol.md", PLAN),
        R / "__init__.py",
        R / "study.py",
        R / "geometry.py",
        prev.R / "teachers.py",
        prev.R / "train.py",
        prev.R / "folds.py",
        *sources,
    )
    c.verify(b)
    return tick, b


def publish(stage, tick, bind, files, **outputs):
    c.verify(bind)
    if "gpu" in outputs:
        used = outputs["gpu"]
        assert len(used) == 1 and used[0]["physical"] == 0 and used[0]["peak"] < 8 << 30
    report = dict(
        stage=stage,
        cost=c.cost(tick),
        bindings=bind,
        files={k: c.sha(W / k) for k in files},
        **outputs,
    )
    print(stage, c.save(path(stage), report), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("Supply external digest")
    z = c.read(path(stage), pin)
    assert z["stage"] == stage and z["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(z["bindings"])
    return z


def file(r, key):
    return c.check(W / key, r["files"][key])


def weight(arm):
    assert arm in FIT
    return arm + ".safetensors"
