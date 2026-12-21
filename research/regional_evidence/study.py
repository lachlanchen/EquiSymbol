"""Terminal sources, typed and image controls, and file closure."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.answer_region import study as old
from equisymbol.visual_dialogue import regional_evidence as e

A = old.A.parent / "regional-evidence"
W = Path.home() / ".cache" / "equisymbol" / "regional-evidence"
R = Path("research/regional_evidence")
M = c.M
RECORD = "d80ccacb859b2f8032739e5707dc4a01c81d995d666f686a7487f7b4e574aa15"
OUTPUT = "1cdf4514625bdcf608c5ec84b515b0fde755a611c94b478086d0d80f5c69e2e0"
PREVIOUS = "c945ec051e576e95b548919f9e5f586873743f0620baa51ada9034805ffb6fca"
PRODUCT = "cfbee81c275ea46bf3abeb2773a2558549126aed534c0fd0a6cbdb5a1b7279a4"
FRAMES = old.FRAMES
N, VALID = 6468, 1131
PLAN = {
    str(
        A / "protocol.md"
    ): "bd4f192492294a3b1b08ba4b99b983f74cac157b108ca1241a71ee2efdaecfe1",
    str(
        A / "method.md"
    ): "8b607862252092f4e23a7a71b28b4d9672e3552454f917e83fa6204b3432a968",
    str(
        A / "proof.json"
    ): "cdaab9188005fc09de07b04890bd052ab92dd3f48c119e4d851389e53cce8c91",
}


def path(stage):
    if stage not in ("fit", "emit", "seal", "result", "recount", "product"):
        raise ValueError(stage)
    return A / (stage + ".json")


def weight(mode):
    if mode not in e.MODES:
        raise ValueError(mode)
    return e.DIR / (mode + ".safetensors")


def start(stage, gpu=False):
    begin = c.start()
    if int(c.cost(begin)["memory.max"]) > (20 if gpu else 8) << 30:
        raise RuntimeError("Resource allowance exceeded")
    if not gpu and os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise RuntimeError("Expected CPU only")
    if path(stage).exists():
        raise FileExistsError(stage)
    c.verify(PLAN)
    os.umask(0o077)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.stat().st_mode & 0o077:
        raise ValueError("Confine study files")
    return begin


def bind(stage, *more):
    return {
        **PLAN,
        **old.plan(),
        **c.common(),
        **c.pins(
            [
                R / "__init__.py",
                R / "study.py",
                R / (stage + ".py"),
                old.R / "study.py",
                old.R / "fetch.py",
                old.R / "source.py",
                M / "answer_region.py",
                M / "regional_evidence.py",
                *more,
            ]
        ),
    }


def release(stage, begin, bound, **kwargs):
    c.verify(bound)
    f = path(stage)
    digest = c.save(f, dict(stage=stage, bindings=bound, cost=c.cost(begin), **kwargs))
    f.chmod(0o644)
    print(stage, digest, round(c.cost(begin)["wall_s"], 2), flush=True)


def read(stage, pin):
    if not pin:
        raise ValueError("Missing external SHA")
    r = c.read(path(stage), pin)
    if r["stage"] != stage or not PLAN.items() <= r["bindings"].items():
        raise ValueError("Bad stage")
    c.verify(r["bindings"])
    return r


def trained(pin, load=False):
    r = read("fit", pin)
    if (
        r["record"] != RECORD
        or r["rows"] != N
        or set(r["models"]) != set(e.MODES)
        or not all(
            v["updates"] == 2842 and len(v["epochs"]) == 14
            for v in r["models"].values()
        )
    ):
        raise ValueError("Need four complete fits")
    checked = {m: c.check(weight(m), r["models"][m]["weights"]) for m in e.MODES}
    if load:
        return {m: e.restore(f, m) for m, f in checked.items()}
    return r
