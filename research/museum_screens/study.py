"""One local process, registered source hashes and immutable stage receipts."""

from pathlib import Path
import os

from research.visual_dialogue import common as c
from research.open_reading import study as book

NAME = "museum-screens"
R = Path("research/museum_screens")
A, W = c.BASE / NAME, c.HOME / NAME
PLAN = "141a071808284f4a2c90f80e0822bb0a23588b1dfe3db44799ebf2a2416d8b2a"
EXPORT = "eda99c37b64d9e3af0afbb51c9d6135ec9b86a9e61093a85f34950ab5232c3ee"
LANGS = ("en", "sc", "tc")
ARMS = ("screen", "typed", "exchange")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *paths):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("-1", "")
    assert int(c.cost(t)["memory.max"]) <= 6 << 30
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    b = c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            book.R / "study.py",
            "research/visual_dialogue/common.py",
            c.check(A / "protocol.md", PLAN),
            c.check(book.path("export"), EXPORT),
            *paths,
        ]
    )
    return t, b


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert (
        d["stage"] == stage
        and d["verified"]
        and d["bindings"][str(A / "protocol.md")] == PLAN
    )
    assert d["bindings"][str(book.path("export"))] == EXPORT
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, **kwargs):
    c.verify(b)
    cost = c.cost(t)
    assert cost["wall_s"] < 120 * 60 and cost["memory.swap.peak"] == "0"
    pin = c.save(
        path(stage), dict(stage=stage, cost=cost, bindings=b, verified=True, **kwargs)
    )
    read(stage, pin)
    print(stage, pin, flush=True)


def label(lang):
    return "en" if lang == "en" else "zh"


def pages(doc):
    for case in doc["sources"]:
        key = case["id"]
        image = c.check(W / (key + ".png"), case["file"])
        item = c.read(W / (key + ".json"), case["capture"])
        assert (
            case["url"] == item["url"]
            and case["file"] == item["file"]
            and item["key"] == key
        )
        yield case, image, item["region"]["text"]
