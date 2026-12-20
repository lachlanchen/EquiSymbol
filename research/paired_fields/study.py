"""Fixed public and private addresses for reading a pair of pages."""

from pathlib import Path
import os
import re
import unicodedata
from research.visual_dialogue import common as c
from research.follow_ink import study as pages

R = Path("research/paired_fields")
M = Path("equisymbol/visual_dialogue")
E = c.BASE / "paired-fields"
W = c.HOME / "paired-fields"
STORE = Path(
    os.environ.get(
        "EQUISYMBOL_PAIR_CACHE", Path.home() / ".cache/equisymbol/paired-fields"
    )
)
SEED = 1200394
LIMIT = 96
FITS = ("answer", "match")
ARMS = ("public", *FITS)
DESIGN = {
    str(
        E / "protocol.md"
    ): "8d97cf93f8559ec2a272ce9a477a85264de988b731edaff55bcb13333159442f",
    str(
        E / "method.md"
    ): "29a9fb82fa0dd8ab9a86fd12a86263218d26ea3dcb01dcdd8889695e5ccedc49",
    str(
        pages.E / "sources.json"
    ): "577606f200be6ab6a0428f69a50d22862bc848d6ac317493bc6d5a1c526b53e3",
}


def plan(*files):
    c.verify(DESIGN)
    return {
        **DESIGN,
        **c.pins([R / "study.py", c.R / "common.py", pages.R / "study.py", *files]),
    }


def digest(*parts):
    return c.digest("paired-fields/1200394/" + "/".join(map(str, parts)))


def clean(s):
    return " ".join(unicodedata.normalize("NFKC", s or "").casefold().split())


def key(name):
    return E / (name + ".json")


def read(name, pin, *, verify=True):
    if not re.fullmatch(r"[a-f0-9]{64}", pin):
        raise ValueError("Supply the saved external digest")
    obj = c.read(key(name), pin)
    if verify:
        c.verify(obj["bindings"])
        if not DESIGN.items() <= obj["bindings"].items():
            raise ValueError("Wrong design version")
    return obj


def begin(name, budget=8):
    tick = c.timeline()
    stat = c.cost(tick)
    if (
        not __debug__
        or len(stat["cores"]) != 1
        or not stat["invocation"]
        or stat["memory.swap.max"] != "0"
        or int(stat["memory.max"]) > budget << 30
    ):
        raise RuntimeError("Use one bounded CPU core with no swap")
    if key(name).exists():
        raise FileExistsError(name)
    return tick


def close(name, start, **record):
    if not DESIGN.items() <= record["bindings"].items():
        raise ValueError("Design omitted")
    c.verify(record["bindings"])
    meta = dict(record, cost=c.cost(start))
    c.save(key(name), meta)
    print(
        "sealed", name, c.sha(key(name)), round(meta["cost"]["wall_s"], 3), flush=True
    )
