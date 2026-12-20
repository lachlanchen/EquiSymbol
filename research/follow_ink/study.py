"""Common addresses for the public, page-conditioned reader."""

from pathlib import Path
import os
import re
import unicodedata

from research.visual_dialogue import common as c

E = c.BASE / "follow-ink"
W = c.HOME / "follow-ink"
R = Path("research/follow_ink")
M = Path("equisymbol/visual_dialogue")
CACHE = Path(
    os.environ.get(
        "EQUISYMBOL_FOLLOW_CACHE", Path.home() / ".cache/equisymbol/follow-ink"
    )
)
SEED = 1200393
FITS = ("write", "follow")
ARMS = ("public", *FITS, "silent-write", "silent-follow")
LANGS = ("en", "zh", "es", "de")
LIMIT = 64
METHOD = {
    str(
        E / "protocol.md"
    ): "0b2a89343f2ef7b15434f825dd2d8a78d1fa9146efc09fa5b7c978f5df809192",
    str(
        E / "method.md"
    ): "758873b867256dae0e847bb082b7d4e5764f9522a64107b8cf01780da0a59c6b",
}


def rank(*items):
    return c.digest("follow-ink/1200393/" + "/".join(map(str, items)))


def norm(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def start(name, *, budget=8):
    tick = c.timeline()
    stat = c.cost(tick)
    if (
        not __debug__
        or len(stat["cores"]) != 1
        or not stat.get("invocation")
        or stat.get("memory.swap.max") != "0"
        or int(stat["memory.max"]) > budget << 30
    ):
        raise RuntimeError("Use one bounded core with swap disabled")
    if (E / (name + ".json")).exists():
        raise FileExistsError(name)
    return tick


def bindings(*files):
    c.verify(METHOD)
    return {**METHOD, **c.pins((R / "study.py", *files))}


def receipt(name, pin):
    if not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("Supply the independent full SHA")
    data = c.read(E / (name + ".json"), pin)
    c.verify(data["bindings"])
    return data


def publish(name, record, tick):
    record["cost"] = c.cost(tick)
    dest = E / (name + ".json")
    c.save(dest, record)
    print("sealed", name, c.sha(dest), round(record["cost"]["wall_s"], 3), flush=True)
