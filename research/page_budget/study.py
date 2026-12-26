"""One authenticated model and paired readings of numerical cells."""

from pathlib import Path
import os

from research.visual_dialogue import common as c

A = c.BASE / "page-budget"
W = c.HOME / "page-budget"
R = Path("research/page_budget")
L = Path("ilm-language-files.txt")
B = c.BASE / "glyph-page"
BASE = B / "install.json"
PUBLIC = B / "examples/glyphs"
PROOF = "840b011060e4e56e1b36798f1988c1f33434fefa454faaa4b630ab6b747be0b8"
PLAN = "5101c6a775d6079183d5628cf6e82ea9e19241ebbf745ffae9e3b3a38c8c512c"
THEORY = "9c3a8c92ffeb5d4e5e92e2c199b3731f08503457f772d2bb2724ac5c86641ced"
PACK = "60bfc796d2a3d7eda1a744330c84e43d46b38f373d42c1aee7dac83371a12bf9"
M = Path("equisymbol/visual_dialogue/page_budget.py")
API = Path("equisymbol/language.py")
LEAN = Path("research/formal/PageBudget.lean")
VIEWS = ("raw", "edges", "packed")
ARMS = (
    ("original", "original", "raw", 896),
    ("ink", "ink", "raw", 896),
    ("edges", "ink", "edges", 896),
    ("packed", "ink", "packed", 896),
    ("large", "ink", "raw", 2560),
)
INPUT = W / "input"
OUTPUT = W / "answer"
TRACE = W / "rows.jsonl.gz"
PANEL = W / "cases.json"


def path(name):
    return A / (name + ".json")


def begin(name, gpu=False):
    t = c.start()
    device = os.getenv("CUDA_VISIBLE_DEVICES", "")
    assert (
        (device == "0")
        if gpu
        else (device in ("", "-1") and int(c.cost(t)["memory.max"]) <= 12 << 30)
    )
    for x, p in {
        path("proof"): PROOF,
        A / "protocol.md": PLAN,
        A / "theory.md": THEORY,
        L: PACK,
    }.items():
        c.check(x, p)
    if path(name).exists():
        raise FileExistsError(name)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
        and W.stat().st_uid == os.getuid()
    )
    proof = c.read(path("proof"), PROOF)["modules"][str(LEAN)]
    assert proof["count"] == 11
    c.check(LEAN, proof["source"])
    return t


def bind(*more):
    return c.common() | c.pins(
        [
            R / "study.py",
            R / "__init__.py",
            API,
            L,
            M,
            A / "protocol.md",
            A / "theory.md",
            LEAN,
            path("proof"),
            *more,
        ]
    )


def read(name, pin):
    if not pin:
        raise ValueError("Supply the external release hash")
    d = c.read(path(name), pin)
    assert d["stage"] == name and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def publish(name, t, bound, **values):
    c.verify(bound)
    sig = c.save(path(name), dict(stage=name, bindings=bound, cost=c.cost(t), **values))
    print(name, sig, round(c.cost(t)["wall_s"], 3), flush=True)


def fileset(item):
    return {f: c.digest(v) for f, v in item.files.items()}


def order(index):
    j = index % len(ARMS)
    return ARMS[j:] + ARMS[:j]


def electricity(first, last):
    if not first.get("boards") or not last.get("boards"):
        return None
    a, b = first["boards"][0], last["boards"][0]
    assert a["uuid"] == b["uuid"] and b["millijoules"] >= a["millijoules"]
    return (b["millijoules"] - a["millijoules"]) / 1000
