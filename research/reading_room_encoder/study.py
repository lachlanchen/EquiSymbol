import os
from pathlib import Path
from research.reading_shelf import study as v
from research.reading_shelf.study import b as b, c as c, ed as ed

R = Path("research/reading_room_encoder")
W = c.HOME / "reading-room-encoder"
A = c.BASE / "reading-room-encoder"
S = b.S
PLAN = "fd4682434907ae1fb990642e2bd6a6e01a0d1daf3ec6e53438087c4f1f5cc7b8"
WORK = Path("paper/visual-language/nature.pdf")
PRINT = "8b4ed72ba521c63ba300884c89a89acd3591a68d73377a6b7888eaaf26d6fc6b"
SPEC = ("picture", "joint_typed")
FIRST = tuple(j for i in range(0, 72, 8) for j in (i, i + 7))


def path(name):
    return A / (name + ".json")


def begin(name, *assets, gpu=False):
    t = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 11) << 30
    if path(name).exists():
        raise FileExistsError(name)
    W.mkdir(exist_ok=True, parents=True, mode=0o700)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and not W.stat().st_mode & 0o077
    )
    return t, c.common() | c.pins(
        (
            c.check(A / "protocol.md", PLAN),
            R / "__init__.py",
            R / "study.py",
            S / "loan.py",
            S / "routes.py",
            S / "embedding.py",
            S / "books.py",
            S / "pages.py",
            S / "volume_store.py",
            S / "shelf.py",
            S / "library.py",
            S / "postings.py",
            S / "index.py",
            v.R / "study.py",
            b.R / "study.py",
            b.R / "editions.py",
            v.path("vectors"),
            v.path("installed"),
            b.path("books"),
            *assets,
        )
    )


def publish(stage, start, bind, **fields):
    c.verify(bind)
    print(
        stage,
        c.save(
            path(stage), dict(stage=stage, bindings=bind, cost=c.cost(start), **fields)
        ),
        flush=True,
    )


def read(stage, pin):
    release = c.read(path(stage), pin)
    c.verify(release["bindings"])
    assert (
        release["stage"] == stage
        and release["bindings"][str(A / "protocol.md")] == PLAN
    )
    return release


def file(r, name):
    return c.check(W / name, r["files"][name])


def rows(r, name):
    return list(c.consume(W / name, r["files"][name]))
