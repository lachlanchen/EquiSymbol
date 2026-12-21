"""Per-phase reference custody and signed inputs for a closed comparison."""

from contextlib import contextmanager
from pathlib import Path
import os

from research.visual_dialogue import common as c

A = c.BASE / "temporary-letters"
W = c.HOME / "temporary-letters"
R = Path("research/temporary_letters")
M = c.M
K = Path("research/ink_in_context")
SEED = 1200427
N = 594
EDIT = ("first", "second")
TYPES = ("typed", "picture")
ARMS = ("single", "cycle", "all")
PAST = ("predict", "transfer")
PIN = {
    str(
        A / "protocol.md"
    ): "39d8988cb21802ec27b01f6c7e3a483b204610e8a6d1db2d29c319a827551de4",
    str(
        A / "sources.lock.json"
    ): "2d270f33c5fc5804b04781f5dd6ded28ac2999834f78bcdf1c8910818d1d7e81",
    str(
        A / "method.md"
    ): "31b4fe438a375ad78c2d6a145fbd3701c52934787876b63e8f530f95dd7754e9",
    str(
        A / "proof.json"
    ): "2fe0d9c2c48ca8d1ab7329b1167e4218ce048a9920a4459aa8c685a8737afce1",
}
COMMAND = Path("models/glyph-stream/ink-in-context")
FILES = ("readings.jsonl.gz", "responses.zip", "timed.jsonl.gz")
INPUTS = (
    K / "compose.py",
    K / "study.py",
    K / "produce.py",
    K / "press.py",
    COMMAND / "detector.json",
    COMMAND / "lines.safetensors",
    M / "ink_slots.py",
    M / "temporary_letters.py",
    M / "letter_reader.py",
    M / "reading.py",
    M / "reading_field.py",
    M / "picture_memory.py",
    M / "prompt.py",
    M / "surface.py",
    "equisymbol/sightline.py",
    "equisymbol/visible_reply.py",
    "research/follow_ink/machine.py",
    "research/stream_runtime.py",
    "research/reading_field/fetch.py",
    "radial/stream_exchange.py",
    "radial/stream_tape.py",
    "radial/stream_folio.py",
    "models/glyph-stream/bytes.json",
)


def locked():
    return c.read(A / "sources.lock.json", PIN[str(A / "sources.lock.json")])


def path(stage):
    if stage not in ("emit", "seal", "result", "recount", "examples", "desk"):
        raise ValueError("Unknown study stage")
    return A / (stage + ".json")


def start(stage, *extras, gpu=False):
    t = c.start()
    if int(c.cost(t)["memory.max"]) > (20 if gpu else 8) << 30:
        raise RuntimeError("Memory ceiling")
    if not gpu and os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        raise RuntimeError("Use a CPU")
    if path(stage).exists():
        raise FileExistsError(path(stage))
    os.umask(0o077)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.stat().st_mode & 0o077:
        raise PermissionError("Use private storage for source material")
    c.verify(PIN)
    return t, {
        **PIN,
        **c.common(),
        **c.pins(
            [R / "__init__.py", R / "study.py", R / (stage + ".py"), *INPUTS, *extras]
        ),
    }


def publish(stage, t, b, **details):
    c.verify(b)
    cost = c.cost(t)
    key = c.save(path(stage), dict(stage=stage, cost=cost, bindings=b, **details))
    path(stage).chmod(0o644)
    print(stage, key, round(cost["wall_s"], 3), flush=True)


def receipt(stage, pin):
    if not pin or len(pin) != 64:
        raise ValueError("Use an authenticated receipt")
    r = c.read(path(stage), pin)
    if r["stage"] != stage or not PIN.items() <= r["bindings"].items():
        raise ValueError("Wrong comparison")
    c.verify(r["bindings"])
    return r


def closure(pin):
    data = receipt("seal", pin)
    emit = receipt("emit", data["emit"])
    if (
        data["prints"] != N
        or emit["prints"] != N
        or emit["files"] != data["files"]
        or set(data["files"]) != set(FILES)
    ):
        raise ValueError("Missing source or answer")
    for name, h in data["files"].items():
        c.check(W / name, h)
    return data


@contextmanager
def images():
    from research.ink_in_context import compose

    h = locked()["sources"]
    with compose.archive(h, "two") as early, compose.archive(h, "four.zip") as further:
        yield dict(two=early, four=further)


def timings(i):
    j = i % len(ARMS)
    return ARMS[j:] + ARMS[:j]
