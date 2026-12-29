"""Inputs, resources and custody of the original photographs and answers."""

from base64 import b64decode
from pathlib import Path
from zipfile import ZipFile
import os

from research.document_eye import package
from research.reading_neighbors import study as prior
from research.reading_neighbors.study import (
    c as c,
    z as z,
    s as s,
    previous as previous,
)

A = c.BASE / "mark-transfer"
W = c.HOME / "mark-transfer"
R = Path("research/mark_transfer")
S = z.S
PLAN = "3d8031fb97ebee9afa0d82c22b2d1fd2febd384f4396d80408f1580e1ae107b7"
N = 320
MINIMUM = 256
SEED = 512082
CASES = "cases.gz"
PHOTOS = "images.zip"
ARMS = ("field", "image", "off", "moved", "ink", "other_q", "other_p")
WEIGHTS = Path("models/glyph-stream/ink-prediction/ink.safetensors")
WRITER = "8e5a4e23113bf21106c5bf0b19116783b464d969502a946f2800d53644bb5acf"


def path(name):
    return A / (name + ".json")


def start(stage, *parts, gpu=False):
    tick = c.start()
    assert not path(stage).exists()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(tick)["memory.max"]) <= ((20 if gpu else 11) << 30)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and (W.stat().st_mode & 0o077) == 0
    )
    os.umask(0o077)
    c.check(A / "protocol.md", PLAN)
    proof = c.read(path("kernel"))
    module = Path("research/formal/MarkTransfer.lean")
    c.check(module, proof["modules"][str(module)]["source"])
    c.check(WEIGHTS, WRITER)
    bound = c.pins(
        [
            module,
            path("kernel"),
            A / "protocol.md",
            R / "__init__.py",
            R / "study.py",
            prior.R / "study.py",
            previous.R / "study.py",
            z.R / "study.py",
            z.R / "raw.py",
            z.path("reservation"),
            z.path("package"),
            prior.path("reservation"),
            S / "mark_transfer.py",
            S / "glance.py",
            S / "companion.py",
            S / "session.py",
            S / "observe.py",
            S / "retina.py",
            WEIGHTS,
            "equisymbol/language.py",
            "equisymbol/reading_recipes.py",
            "equisymbol/sightline_model.py",
            "equisymbol/visual_dialogue/network.py",
            "equisymbol/visual_dialogue/prompt.py",
            "equisymbol/visual_dialogue/reading_field.py",
            "equisymbol/visual_dialogue/sightline.py",
            "equisymbol/visual_dialogue/surface.py",
            "radial/stream_actions.py",
            "radial/stream_visible_law.py",
            *package.contract(),
            *parts,
        ]
    )
    return tick, c.common() | bound


def read(stage, pin):
    assert len(pin) == 64
    item = c.read(path(stage), pin)
    assert item["stage"] == stage and item["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(item["bindings"])
    return item


def publish(stage, t, bound, **fields):
    c.verify(bound)
    pin = c.save(
        path(stage), dict(stage=stage, bindings=bound, cost=c.cost(t), **fields)
    )
    read(stage, pin)
    print(stage, pin, flush=True)


def file(record, key):
    return c.check(W / key, record["files"][key])


def rows(record, key):
    return c.consume(W / key, record["files"][key])


def sources(pin):
    data = read("reservation", pin)
    units = list(rows(data, CASES))
    assert data["qualified"] and MINIMUM <= len(units) == data["n"] <= N
    for i, u in enumerate(units):
        u["binary"] = b64decode(u.pop("q"), validate=True)
        assert (
            u["index"] == i
            and c.digest(u["binary"]) == u["ink"]
            and 0 < len(u["binary"]) <= 128 * 96
        )
    with ZipFile(file(data, PHOTOS)) as bank:
        assert bank.namelist() == [u["sha"] for u in units]
    assert (
        len(set(r["sha"] for r in units))
        == len(set(r["ink"] for r in units))
        == len(units)
    )
    return data, units
