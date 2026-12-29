"""Receipts for the question-level agreement comparison."""

from pathlib import Path
import os

from research.reading_navigation import study as n, collection as data
from research.reading_navigation.study import c as c, o
from research.reading_navigation.release import r
from zipfile import ZipFile

A = c.BASE / "reading-agreement"
W = c.HOME / "reading-agreement"
R = Path("research/reading_agreement")
PROTOCOL = "90fe1e5d22336e0fd28e210a9cc8b7e3b69d6128701ae852a097e7301a54ce35"
SEED = 312030


def path(name):
    return A / (name + ".json")


def begin(stage, *items):
    tick = c.start()
    assert not path(stage).exists()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    assert int(c.cost(tick)["memory.max"]) <= 11 << 30
    os.umask(0o077)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and not W.stat().st_mode & 0o077
        and W.stat().st_uid == os.getuid()
    )
    return tick, c.common() | c.pins(
        [
            c.check(A / "protocol.md", PROTOCOL),
            R / "__init__.py",
            R / "study.py",
            n.R / "collection.py",
            n.R / "study.py",
            n.R / "release.py",
            n.R / "passages.py",
            o.R / "study.py",
            o.R / "release.py",
            o.S / "routes.py",
            o.S / "navigation.py",
            o.S / "agreement.py",
            *items,
        ]
    )


def read(stage, pin):
    result = c.read(path(stage), pin)
    assert (
        result["stage"] == stage
        and result["bindings"][str(A / "protocol.md")] == PROTOCOL
    )
    c.verify(result["bindings"])
    return result


def publish(stage, t, b, **obj):
    c.verify(b)
    digest = c.save(path(stage), dict(stage=stage, cost=c.cost(t), bindings=b, **obj))
    read(stage, digest)
    print(stage, digest, flush=True)


def inputs(pin):
    lock = n.read("seal", pin)
    written = n.read("write", lock["write"])
    manifest, db, picks = data.load_cases(written["pickup"])
    assert (
        written["outputs"] == lock["outputs"]
        and len(picks) == written["questions"] == manifest["rows"]
    )
    assert lock["source"] == written["source"] == manifest["reserve"]
    return manifest, db, picks


def stream(windows, rec):
    selected = windows[rec["window"]]
    i, j = rec["start"], rec["end"]
    assert 0 <= i < j <= len(selected) and j - i <= 48
    return selected[i:j]


def verified(pin):
    lock = read("seal", pin)
    _, db, picks = inputs(lock["navigation"])
    replies = list(c.consume(W / "answers.gz", lock["files"]["answers.gz"]))
    assert len(db.rows) == len(replies) == lock["questions"]
    seen = set()
    with ZipFile(c.check(W / "pixels.zip", lock["files"]["pixels.zip"])) as archive:
        for handle, row, guess in zip(db.rows, replies, picks, strict=True):
            assert handle["id"] == row["id"] and set(row["arms"]) == set(data.CASES)
            for mode, rec in row["arms"].items():
                assert rec["route"] == [
                    guess[mode][k] for k in ("window", "start", "end")
                ]
                raw = db.ink(stream(handle["windows"], rec))
                assert c.digest(raw) == rec["display"]
                seen.add(rec["display"])
                assert r.archive(archive, rec["packet"]) == raw
    assert len(seen) == lock["surfaces"]
    return lock, db, picks, replies
