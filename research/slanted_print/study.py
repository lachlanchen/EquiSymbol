"""Experiment invariants, hardware budget and dependency verification."""

import os
from pathlib import Path

from research.open_reading import study as old
from equisymbol.slanted_print import bundle as code
from research.visual_dialogue import common as c

NAME = "slanted-print"
R = Path("research/slanted_print")
A, W = c.BASE / NAME, c.HOME / NAME
PLAN = "4180038baedd56af4fd69db92e478b2223bab842b1458715cd9f601f4614059c"

SEED = 30270221
E = Path("equisymbol/slanted_print")
EXPORTED = "eda99c37b64d9e3af0afbb51c9d6135ec9b86a9e61093a85f34950ab5232c3ee"
RELEASE = "0937ba9850e7cc8f9d817ddd246a62c2d9ba1a7375fee674bc5218914e7f0321"
CONTROL = "d7b79d17889ef715159037a5bd0fe3e534e0bdda949fe1103b9ed34f5fba5b06"
RECEIPTS = "cae09a524293f9ad5e53d51fb447a68194102536397865fbdf5b187c23093535"
SEALED = "f6764428b4b69763f8b5973ff0ae4c4507c18b7dc1cc15e6f9c1eaa1216657b2"
CONFIRM = "4e1935a8cf418235469937d0daa2a72c3f4e859c7be4ea1b34a66548da51299a"
ORIGINS = ("en", "zh")
PAGES = "8ee4f9de7b8b79d5c4d902a0759af3e9ac684a0c078a649e642870ff309a3cdf"
OLD_OUTPUT = "d1e9bc6cc214681cf4009cb915c4410a5e22f1251e61c0aec9a2d2d601547c47"
L = Path("models/glyph-stream")
TILES = (L / "tiles/manifest.json", L / "tiles/palette.bin", L / "bytes.json")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 6 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("-1", "")
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and W.stat().st_uid == os.getuid()
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    b = c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            c.check(A / "protocol.md", PLAN),
            E / "__init__.py",
            E / "bundle.py",
            E / code.PART.name,
            *(p.relative_to(Path.cwd()) for p in code.SOURCE),
            old.R / "study.py",
            c.check(old.path("export"), EXPORTED),
            c.check(old.path("python"), RELEASE),
            c.check(old.path("score"), CONTROL),
            *more,
        ]
    )
    return t, b


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert (
        d["stage"] == stage
        and d["verified"]
        and d["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, **values):
    c.verify(b)
    cost = c.cost(t)
    storage = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert storage < 6 << 30 and cost["wall_s"] < 150 * 60
    assert cost["memory.swap.peak"] == "0"
    out = c.save(
        path(stage),
        dict(
            stage=stage, bindings=b, cost=cost, storage=storage, verified=True, **values
        ),
    )
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
