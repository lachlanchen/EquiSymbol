from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.page_alphabet import study as prior
from research.inline_glyphs import choose

W = c.HOME / "glyph-citations"
A = c.BASE / "glyph-citations"
R = Path("research/glyph_citations")
M = c.M / "glyph_citations.py"
PLAN = "30d9f270d3f467ea8a63cf626226d6e4f3ff3e2446e43ae9a9f2f1ff0902d45d"
METHOD = "f3b3045df1497529bb5f81a7294d543ee70f28b29dd18ff98ab8a0c2a2580ea7"
MODES = ("original", "ink")
VIEWS = ("actual", "supplied", "moved")


def path(name):
    return A / f"{name}.json"


def begin(name, gpu=False):
    start = c.start()
    if gpu != (os.getenv("CUDA_VISIBLE_DEVICES") == "0"):
        raise ValueError("Wrong stage")
    if path(name).exists():
        raise FileExistsError(name)
    c.check(A / "protocol.md", PLAN)
    c.check(A / "method.md", METHOD)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    return start


def bind(*extra):
    return c.common() | c.pins(
        [
            A / "protocol.md",
            A / "method.md",
            R / "__init__.py",
            R / "study.py",
            R / "project.py",
            M,
            choose.SOURCE,
            choose.R / "choose.py",
            prior.R / "study.py",
            c.M / "volume.py",
            c.M / "inline.py",
            c.M / "atlas_book.py",
            c.M / "library.py",
            c.M / "columns.py",
            c.M / "ink_writer.py",
            c.M / "prompt.py",
            c.M / "network.py",
            c.M / "surface.py",
            "research/reading_field/study.py",
            "equisymbol/sightline_model.py",
            "radial/stream_shelf.py",
            "research/visual_library/ledger.py",
            *extra,
        ]
    )


def read(name, pin):
    if not pin:
        raise ValueError("Missing external pin")
    x = c.read(path(name), pin)
    assert x["stage"] == name and x["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(x["bindings"])
    return x


def publish(name, start, bound, **data):
    c.verify(bound)
    h = c.save(path(name), dict(stage=name, bindings=bound, cost=c.cost(start), **data))
    print(name, h, round(c.cost(start)["wall_s"], 3), flush=True)
