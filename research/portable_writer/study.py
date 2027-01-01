"""Bind the three existing experiments before repacking or generating."""

import os
from pathlib import Path
from research.visual_dialogue import common as c
from research.coherent_reading import study as camera
from research.ink_translation import study as trained
from equisymbol.portable_writer import build

NAME = "portable-writer"
A, W = c.BASE / NAME, c.HOME / NAME
R, E = Path("research/portable_writer"), Path("equisymbol/portable_writer")
PLAN = "70fa37bb794ca318b6ac6b93bacf0fe1f89fd97980681610107d69e14fe933fe"
KERNEL = "4af29e214f7406ace281c3e2b365df81a10af721157c167a82b33eca3c0208ce"
PROGRAM = "press.wasm"
PACKAGE = "press.eqw"
SOURCE = "camera.js"
CODE = [E / x for x in ("__init__.py", "build.py", "write.js", "write.cpp")]
CLOCK = 30270227


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more):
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
    core = (
        *CODE,
        R / "study.py",
        R / "__init__.py",
        trained.R / "study.py",
        camera.R / "study.py",
        "research/visual_dialogue/common.py",
        "tools/read_glyphs.py",
        "research/vision_paths.py",
        "research/formal/BlockPen.lean",
        "equisymbol/portable_lines/build.py",
        c.check(A / "kernel.json", KERNEL),
        c.check(A / "protocol.md", PLAN),
    )
    return t, c.pins(dict.fromkeys([*core, *more]))


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert (
        d["stage"] == stage
        and d["verified"]
        and d["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(d["bindings"])
    return d


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])


def save(k, data):
    path = W / k
    if path.exists():
        assert path.read_bytes() == data
        return c.sha(path)
    return c.install(path, lambda f: f.write(data))


def finish(stage, t, b, **kw):
    cost = c.cost(t)
    size = sum(f.stat().st_size for f in W.rglob("*") if f.is_file())
    assert (
        size < 4 << 30 and cost["memory.swap.peak"] == "0" and cost["wall_s"] < 170 * 60
    )
    c.verify(b)
    key = c.save(
        path(stage),
        dict(stage=stage, bindings=b, verified=True, cost=cost, storage=size, **kw),
    )
    read(stage, key)
    print(stage, key, flush=True)


def scripts(export):
    program = build.worker_code(file(export, PROGRAM).read_bytes(), export["writer"])
    assert c.digest(program) == export["javascript"]
    return file(export, SOURCE).read_bytes() + b"\n" + program


def base(export):
    r = export["base"]
    assert r["file"] == "read-" + r["sha"][:16] + ".eqm"
    return c.check(Path("docs") / r["file"], r["sha"])


def spec(export):
    return {k: export["base"][k] for k in ("size", "sha", "raw")}


def weights(export):
    arm = export["arm"]
    d = trained.read(arm, export["trained"])
    assert d["course"] == export["course"] and d["book"] == export["book"]
    return trained.file(d, arm + ".safetensors")
