"""Integrity and custody of the licensed multilingual material."""

import os
from pathlib import Path

from research.visual_dialogue import common as c

A = c.BASE / "parallel-pages"
W = c.HOME / "parallel-pages"
R = Path("research/parallel_pages")
B = Path(".local/tenfold-dialogue")
PLAN = "8090f86a08d331d6e2565d91d7504094f08d5ddfbd7f322105869953a160920f"
REV = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
SOURCES = {
    "eng_Latn": (
        B / "eng_Latn.jsonl",
        "15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31",
    ),
    "zho_Hans": (
        B / "zho_Hans.jsonl",
        "f3b7915eaa27e44225979ffd38708c5beee63d28bea27a91253e5fe68e2fa147",
    ),
    "zho_Hant": (
        W / "zho_Hant.jsonl",
        "7135a657cdac9c45c1ce8cb59a778dcd55dbb55c6d074dfef0b32aa3f450e395",
    ),
}
SEED = 1200473
LANG = tuple(SOURCES)
ARMS = ("original", "ink", "plane")
ROUTES = ("print", "reverse", "exchange", "typed")
ROSTER = W / "records.jsonl.gz"


def path(stage):
    return A / (stage + ".json")


def begin(stage, gpu=False):
    os.umask(0o077)
    t = c.start()
    if path(stage).exists():
        raise FileExistsError(path(stage))
    if gpu and os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Only device 0")
    if not gpu and (
        os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
        or int(c.cost(t)["memory.max"]) > 12 << 30
    ):
        raise RuntimeError("CPU stage with at most 12 GiB")
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Expected private storage")
    c.check(A / "protocol.md", PLAN)
    return t


def bind(*files):
    return c.common() | c.pins(
        [A / "protocol.md", R / "__init__.py", R / "study.py", *files]
    )


def read(stage, pin):
    if not pin:
        raise ValueError("Required external digest")
    record = c.read(path(stage), pin)
    if record["stage"] != stage or record["bindings"][str(A / "protocol.md")] != PLAN:
        raise ValueError("Protocol mismatch")
    c.verify(record["bindings"])
    return record


def publish(stage, start, bindings, **extra):
    c.verify(bindings)
    out = c.save(
        path(stage), dict(stage=stage, cost=c.cost(start), bindings=bindings, **extra)
    )
    print(stage, out, round(c.cost(start)["wall_s"], 2), flush=True)
