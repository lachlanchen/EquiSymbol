"""Study ownership, file pins and training-only restoration for the local view."""

import os
from pathlib import Path

from equisymbol import local_glance as gl
from research.visual_dialogue import common as c
from research.two_sided_ink import study as prior, train
from research.reading_chain import study as line
from equisymbol.handwriting_page import camera

R = Path("research/local_glance")
A = c.BASE / "local-glance"
W = c.HOME / "local-glance"
STRENGTH = "strength.json"
PLAN = "5abebf008e14d20e9d281bf71219f65b541890d8ae705380c0cfbc61a3499ce8"
KERNEL = "eb8b973887359f26b4b403910cbaed3f7fa934c2816a31dce412e5b58d086074"
INK = "b6583cd52ee89acd59713c966f9d20862b91289e69513d614209bff797ad1795"
COURSE = "7986834a571e62993dfb75a4c3d4582f026a2710b31442d5f25ba3a766c41d3b"
DENSE = "1e0961b9b7372600238b1b64452e441d6a76d58d179dd505ae2ee540bf01f941"
OLD = "d8db1989dee78f0aa9b0a2e2fd276777f72f2d0deed3bcbc7521a53b39e364c7"
CHECK = "82452e6d80bda51b1d9e661b38ed97c3d73c9cc10e0cd40593ecfdc31716f08c"
BRUSH = "3e9d76aff465c4a960e052949e051d0add7f684a2fc406d070f62ceb293e2ace"
SELECTION = "e66830a7a38902b8ed69c2ca0320aba4787430543e7cc04fffd14c3647d719b5"
DIRECTORY = c.HOME / "handwriting/character/export"
MODEL = DIRECTORY / "reader.json"
SEED = 30270221


def path(name):
    return A / (name + ".json")


def start(name, *more):
    t = c.start()
    os.umask(0o077)
    assert not path(name).exists()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("-1", "")
    assert int(c.cost(t)["memory.max"]) <= 11 << 30
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and W.stat().st_mode & 0o077 == 0
    )
    files = [
        R / "__init__.py",
        R / "study.py",
        c.check(A / "protocol.md", PLAN),
        c.check(path("kernel"), KERNEL),
        "research/formal/LocalGlance.lean",
        "equisymbol/local_glance.py",
        "tests/test_local_glance.py",
        "radial/stream_brush.py",
        "radial/glyph_line.py",
        "radial/glyph_sign.py",
        "radial/glyph_pixels.py",
        "research/visual_dialogue/common.py",
        "research/reading_chain/study.py",
        "equisymbol/handwriting_page.py",
        "equisymbol/paired_capture.py",
        "equisymbol/line_capture.py",
        "equisymbol/visual_grid.py",
        "equisymbol/chain_camera.py",
        "equisymbol/paired_type.py",
        "equisymbol/side_camera.py",
        "equisymbol/side_predictor.py",
        prior.R / "train.py",
        prior.R / "study.py",
        c.check(line.path("fit"), prior.GRAPH),
        c.check(c.BASE / "handwriting/character/selection.json", SELECTION),
        c.check(prior.path("course"), COURSE),
        c.check(prior.path("dense"), DENSE),
        *more,
    ]
    return t, c.pins(list(dict.fromkeys(map(str, files))))


def read(name, pin):
    d = c.read(path(name), pin)
    assert (
        d["stage"] == name
        and d["verified"]
        and d["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(d["bindings"])
    return d


def save(name, t, b, **kw):
    c.verify(b)
    cost = c.cost(t)
    n = sum(f.stat().st_size for f in W.rglob("*") if f.is_file())
    assert n < 4 << 30 and cost["wall_s"] < 10800 and cost["memory.swap.peak"] == "0"
    pin = c.save(
        path(name),
        dict(stage=name, bindings=b, storage=n, cost=cost, verified=True, **kw),
    )
    read(name, pin)
    print(name, pin, flush=True)


def file(report, name):
    return c.check(W / name, report["files"][name])


def rows(report, name):
    return c.consume(W / name, report["files"][name])


def restore(step=0):
    report = c.read(c.BASE / "handwriting/character/selection.json", SELECTION)
    assert report["release"] == BRUSH
    graph = line.read("fit", prior.GRAPH)
    basis = prior.read("course", COURSE)
    weights = prior.read("dense", DENSE)
    eye = camera(graph["optics"])
    gls = gl.Glass.load(MODEL, BRUSH, eye)
    decoder = train.restored("dense", weights, basis["hole"])
    return gl.Camera(eye, decoder, gls, step)


def load(pin):
    d = read("fit", pin)
    data = c.read(file(d, STRENGTH))
    assert (
        data["dense"] == DENSE
        and data["brush"] == BRUSH
        and data["step"] == d["selected"]
    )
    return restore(data["step"])
