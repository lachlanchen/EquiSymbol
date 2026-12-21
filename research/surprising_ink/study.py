"""Integrity checks common to the two studies. No evaluation data are packaged."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from .fetch import A, P, W, PLAN, PUBLIC, DOMAINS

EDITION = "6f20d5b735c9f6b065d4484c8b76fdc30bb32978fa43f4e947929c9df8055ff9"
METHOD = "87cad29cb977d4372dca93e89e39c630cbde7611cac42535ccb0e136dd000d3c"
PREVIOUS = "7e4335f496b424dd3e8e339ba72819b77abb99f0127380317d7382f75930610c"
PREVIOUS_ANSWERS = "6c7826c650628999fbbfbec6c0620585d1bbef01cad884d84890712993073cd7"
PREVIOUS_GRADE = "7a18dd7aba9b54059fbda810589276578d19e8dc1b753d26165f0c50af60d0c5"
PREVIOUS_RECOUNT = "7a985bfc314161bb77a0c0d3adf14592d0c18832b39c00bd0118b1e9ba913e14"
SEED = 1200434
MAXLEN = 64
V = 8192
M = c.M
WEIGHTS = Path("models/glyph-stream/surprising-ink")
PHASES = (
    "enrol",
    "train-data",
    "trial",
    "meaning",
    "permutation",
    "emit",
    "verified",
    "result",
    "recount",
    "transfer",
    "readings",
    "transfer-result",
    "browser",
)


def links():
    return {
        str(PUBLIC): EDITION,
        str(A / "protocol.md"): PLAN,
        str(A / "method.md"): METHOD,
    }


def bindings(*parts):
    return links() | c.pins(
        [
            P / "__init__.py",
            P / "study.py",
            P / "fetch.py",
            "research/visual_dialogue/common.py",
            *parts,
        ]
    )


def path(tag):
    if tag not in PHASES:
        raise ValueError(tag)
    return A / (tag + ".json")


def begin(tag, gpu=False):
    t = c.start()
    if not gpu and (
        os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("-1", "")
        or int(c.cost(t)["memory.max"]) > 8 << 30
    ):
        raise ValueError("CPU only")
    if path(tag).exists():
        raise FileExistsError(tag)
    os.umask(0o077)
    if W.stat().st_mode & 0o077:
        raise ValueError("Private materials")
    c.verify(links())
    original = c.read(PUBLIC)
    if not original["academic_research_only"] or original["domains"] != list(DOMAINS):
        raise ValueError("Verify source terms")
    return t


def finish(tag, t, b, **values):
    if not links().items() <= b.items():
        raise ValueError("Incomplete bindings")
    c.verify(b)
    data = dict(stage=tag, cost=c.cost(t), bindings=b, **values)
    sha = c.save(path(tag), data)
    print(tag, sha, round(data["cost"]["wall_s"], 2), flush=True)


def load(tag, pin):
    if not pin:
        raise ValueError("Missing external release hash")
    r = c.read(path(tag), pin)
    if r["stage"] != tag or not links().items() <= r["bindings"].items():
        raise ValueError("Receipt mismatch")
    c.verify(r["bindings"])
    return r, {str(path(tag)): pin} | r["bindings"]


def norm(x):
    return "".join(v for v in c.normalize(x) if v.isalnum())


def check(files, root=W):
    for k, p in files.items():
        if Path(k).name != k:
            raise ValueError("Local file name required")
        c.check(root / k, p)
