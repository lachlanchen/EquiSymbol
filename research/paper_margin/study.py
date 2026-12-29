"""Independent receipts for margin interventions. Preserve the previous samples."""

import os
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageOps
from radial.stream_folio import png
from research.glyph_measure import study as g
from research.press_test import study as base
from research.visual_dialogue import common as c

A = c.BASE / "paper-margin"
W = c.HOME / "paper-margin"
R = Path("research/paper_margin")
PROGRAM = Path("equisymbol/paper_margin.py")
PROTOCOL = "266a7844f036f05aca71b9d0a8ea284314867d98208d86876b6e99bb25399901"
RESERVE = "ede36650cd91eae2f8979d4b792e2b91f8faeb968bc47a2dbb296da97bd7a4c3"
PREVIOUS = "9e31b0ef8b53a5787899693b6cc394c3207d12da6ab35c8fc847a09315ba4482"
CHECK = "578ab9c2adda2da40b219e378f17443f4aeffdc1a7c4c60a02ab5f807e3017c1"
ALL = ("original", "older", "flow1", "flow2", "crop1", "crop2", "frame1", "frame2")
FORMS = g.FORMS + ("border",)
PANELS = g.PANELS + ("next",)
SEED = 30261231
DRAWS = 10000
LEFT, TOP, RIGHT, BOTTOM = 39, 23, 91, 17
PAPER = (248, 246, 237)


def path(stage):
    return A / (stage + ".json")


def begin(stage, *bindings, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert int(c.cost(t)["memory.max"]) <= (16 if gpu else 11) << 30
    assert not path(stage).exists()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("-1", ""))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    return t, c.common() | c.pins(
        [
            R / "study.py",
            R / "__init__.py",
            g.R / "study.py",
            base.R / "study.py",
            c.check(A / "protocol.md", PROTOCOL),
            c.check(g.path("check"), CHECK),
            c.check(g.path("write"), PREVIOUS),
            c.check(g.path("reservation"), RESERVE),
            *bindings,
        ]
    )


def read(stage, pin):
    r = c.read(path(stage), pin)
    c.verify(r["bindings"])
    assert r["stage"] == stage and r["bindings"][str(A / "protocol.md")] == PROTOCOL
    return r


def finish(stage, t, b, **data):
    c.verify(b)
    digest = c.save(path(stage), dict(stage=stage, cost=c.cost(t), bindings=b, **data))
    read(stage, digest)
    print(stage, digest, flush=True)


def asset(data, name):
    return c.check(W / name, data["files"][name])


def rows(data, name):
    return c.consume(W / name, data["files"][name])


def padded(raw):
    with Image.open(BytesIO(raw)) as im:
        padded = ImageOps.expand(
            im.convert("RGB"), (LEFT, TOP, RIGHT, BOTTOM), fill=PAPER
        )
    assert padded.width != 1024
    return png(padded)


def sources(pin):
    d = read("reservation", pin)
    articles = list(rows(d, g.SOURCE))
    assert d["qualified"] and len(articles) == d["n"]
    assert all(
        u["i"] == i and u["panel"] == PANELS[i // g.N] and len(u["questions"]) == 2
        for i, u in enumerate(articles)
    )
    return d, articles


@contextmanager
def photos(data):
    old = g.read("reservation", RESERVE)
    with ZipFile(g.asset(old, g.IMAGES)) as f, ZipFile(asset(data, g.IMAGES)) as z:

        def one(row, form):
            key = row["media"][form]
            if form == "border":
                body = padded(one(row, "jpeg"))
                assert c.digest(body) == key
                return body
            return base.take(f if row["i"] < 2 * g.N else z, key)

        yield one
