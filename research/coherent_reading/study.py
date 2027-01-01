"""Source identities and resource limits of the common reader."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from equisymbol.coherent_reading import bundle as code

NAME = "coherent-reading"
A, W = c.BASE / NAME, c.HOME / NAME
E, R = Path("equisymbol/coherent_reading"), Path("research/coherent_reading")
ORIGINAL = {
    "coherent-reading/protocol.md": "a3b57a9e9962d8fc15b378b9a239d689924612ed883337b9396643e2e6893e0b",
    "script-twins/reservation.json": "4f1fa5c62c0ad5769b45ca0fb334cd14a79be3fe365f7000cc0b706ced303bc2",
    "script-twins/score.json": "ce5aa2b5d1577c6ae235a02483a489f386c7e8ba7a01f45f4f2e765a11f2c64d",
    "script-twins/export.json": "c902b0129235e92c461eb89eb4438db125fcf6ddb9c2b057f3f3ce8661f74683",
    "slanted-print/reservation.json": "d588dfc516564524bf48d62419322f08df0070b5d4b06f3d3b67391b58f9d15e",
    "evidence-pass/score.json": "47c8a53c64af59137c7b1efc2b7637f05b9c12766c4d57add1b21c3b4698d93e",
    "evidence-pass/reservation.json": "e667e294ca940d4a0882c214ecbc83773346973e6e2efeba5aa4077a2affed5b",
    "evidence-pass/export.json": "cb5b6e1b9a7e6700eae929e10995e7710020aab497904a696df20c43dec40152",
    "evidence-pass/calibration.json": "cb959f3742774eaf63b921310768c58fb2cb6b9099412c04ffe76bd133a9743c",
    "museum-screens/reservation.json": "79b63cd71a558e0644cf739dbfa9530e6864be9b31fc084adc3d1af4815e2c4f",
    "museum-screens/result.json": "f4caa8bcd67f37d5722b7cae9d887dce1f1cb60319050a65c48e5037cd3f74b0",
    "open-reading/site.json": "ba92bb001c9d06e0c84abc0c870f9f0de1ce011679b1536e1be199d618d18744",
    "open-reading/score.json": "d7b79d17889ef715159037a5bd0fe3e534e0bdda949fe1103b9ed34f5fba5b06",
    "open-reading/reservation.json": "8ee4f9de7b8b79d5c4d902a0759af3e9ac684a0c078a649e642870ff309a3cdf",
}
PLAN = ORIGINAL[NAME + "/protocol.md"]
L = Path("models/glyph-stream")
TILES = [L / "tiles/manifest.json", L / "tiles/palette.bin", L / "bytes.json"]
EXPORT = "unified.eqx"


def path(stage):
    return A / (stage + ".json")


def begin(stage, *extra):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 8 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("-1", "")
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        W.is_dir()
        and not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    c.verify({c.BASE / p: v for p, v in ORIGINAL.items()})
    b = c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            E / "__init__.py",
            E / "reader.py",
            "tools/read_glyphs.py",
            "research/visual_dialogue/common.py",
            *[c.BASE / p for p in ORIGINAL],
            *{Path(p).resolve().relative_to(Path.cwd()) for p in code.SOURCES},
            *extra,
        ]
    )
    return t, b


def original(name):
    p = name + ".json"
    return c.read(c.BASE / p, ORIGINAL[p])


def read(stage, pin):
    doc = c.read(path(stage), pin)
    assert (
        doc["stage"] == stage
        and doc["verified"]
        and doc["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(doc["bindings"])
    return doc


def finish(stage, t, b, **kwargs):
    c.verify(b)
    cost = c.cost(t)
    storage = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert (
        storage < 5 << 30
        and cost["wall_s"] < 170 * 60
        and cost["memory.swap.peak"] == "0"
    )
    key = c.save(
        path(stage),
        dict(
            stage=stage, verified=True, bindings=b, cost=cost, storage=storage, **kwargs
        ),
    )
    read(stage, key)
    print(stage, key, flush=True)


def file(doc, key):
    return c.check(W / key, doc["files"][key])


def rows(doc, key):
    return c.consume(W / key, doc["files"][key])


def update(doc):
    return (
        file(doc, EXPORT).read_bytes(),
        doc["model"],
        doc["tilt"],
        doc["engine"],
        doc["cut"],
    )
