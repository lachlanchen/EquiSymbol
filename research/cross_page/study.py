"""Private pages, overt commitments and one training source."""

from pathlib import Path
import os

from research.reading_navigation import study as nav
from research.reading_navigation.study import c as c
from research.press_test import cmrc

A = c.BASE / "cross-page"
W = c.HOME / "cross-page"
R = Path("research/cross_page")
NAME = "cross-page"
PROTOCOL = "94063fdd47598eb4d38e86290ebc76441dc0172d5c496743c9c5c673e9b90b62"
SEED = 612310
TEACH = "afc2cf61bc4b3be20a2a1e9f275a0ad7c7848c8616fdcc8a35951a5b6b84830f"
PREVIOUS = "0457ba110db40eb5b4d083e75979763609e6363d5d815fb3ce16f260329e2f8d"
REPLAY = "c1366a33159c2565e2a5b85d67027f13a84fe2cc3d9307fe9cb27318e499c2fd"
PRINT = "a6bcc4320de33937839c6079b1c26723ecd119547458515536acc842727a8c90"
REVIEW = "d01bd1e51f00117cba6e7ebc9aa6e3b5409698d5dbc4df54de51ceb0811f9bbc"
PANELS = ("fresh", "further", "library")


def path(key):
    return A / (key + ".json")


def begin(name, *extras, gpu=False):
    t = c.start()
    mem = int(c.cost(t)["memory.max"])
    assert mem <= (16 if gpu else 11) << 30
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert not path(name).exists()
    os.umask(0o077)
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    files = [
        c.check(A / "protocol.md", PROTOCOL),
        R / "__init__.py",
        R / "study.py",
        nav.R / "study.py",
        nav.o.R / "study.py",
        cmrc.s.R / "study.py",
        cmrc.s.R / "cmrc.py",
        nav.path("reserve"),
        nav.path("lessons"),
        nav.path("recount"),
        *extras,
    ]
    data = nav.read("lessons", TEACH)
    assert data["rows"] == 136557 and data["reserve"] == PREVIOUS
    nav.read("recount", REPLAY)
    return t, c.common() | c.pins(files)


def read(name, pin):
    d = c.read(path(name), pin)
    assert d["stage"] == name and d["bindings"][str(A / "protocol.md")] == PROTOCOL
    c.verify(d["bindings"])
    return d


def file(d, key):
    return c.check(W / key, d["files"][key])


def rows(d, key):
    return c.consume(W / key, d["files"][key])


def publish(name, t, b, **info):
    c.verify(b)
    pin = c.save(path(name), dict(stage=name, bindings=b, cost=c.cost(t), **info))
    read(name, pin)
    print(name, pin, flush=True)


def lessons():
    import numpy as np

    data = nav.read("lessons", TEACH)

    def matrix(name):
        return np.load(nav.file(data, name + ".npy"), allow_pickle=False, mmap_mode="r")

    return data, matrix("lessons"), matrix("paint")
