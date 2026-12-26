"""Hold the writer and its old one-line study fixed."""

from pathlib import Path
import os

from equisymbol.visual_dialogue import returned_span as p
from research.visual_dialogue import common as c
from research.writing_span import study as earlier

A = c.BASE / "returned-span"
R = Path("research/returned_span")
W = c.HOME / "returned-span"
M = c.M / "returned_span.py"
PROTOCOL = "c03ff2b84451a0e5d73ab9f175044916aaefae38270f82051260226ef728a863"
ORIGINAL = "23d8e63139e827eb2f3951dd07c3c55000381b8fe083d2871297abc3301aef37"


def path(name):
    return A / (name + ".json")


def trained(key):
    if key not in p.FORECASTS:
        raise ValueError("Unknown setting")
    return p.ROOT / (key + ".safetensors")


def begin(name, gpu=False):
    t = c.start()
    visibility = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if visibility not in (("0",) if gpu else ("", "-1")):
        raise RuntimeError("Unexpected resource assignment")
    if int(c.cost(t)["memory.max"]) > (20 if gpu else 12) << 30:
        raise RuntimeError("Missing host limit")
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Private working directory required")
    c.check(A / "protocol.md", PROTOCOL)
    c.check(earlier.path("recount"), ORIGINAL)
    return t


def bind(*more):
    return earlier.bind(A / "protocol.md", M, R / "__init__.py", R / "study.py", *more)


def read(name, pin):
    if not pin:
        raise ValueError("Missing hash")
    result = c.read(path(name), pin)
    assert (
        result["stage"] == name
        and result["bindings"][str(A / "protocol.md")] == PROTOCOL
    )
    c.verify(result["bindings"])
    return result


def publish(name, t, bindings, **out):
    c.verify(bindings)
    pin = c.save(path(name), dict(stage=name, cost=c.cost(t), bindings=bindings, **out))
    print(name, pin, round(c.cost(t)["wall_s"], 2), flush=True)
