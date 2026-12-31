"""Original release addresses and wordless CPU measurements."""

from pathlib import Path
import os
import sys

from research.direct_reader import study as old
from research.visual_dialogue import common as c

PLAN = "dd36b6e7b18dfb7fa8e3d35b67480a0d73a60bf6db6546b995b2a4469f4ecc05"
V = {
    "english": "52a7421da29e8e2639415d3866edfd12699f59b45edb727f1bac9c05c789c73b",
    "cited": "877fe01799a0a53bd95d6b5ffcd034fa21c1507a013089648a7817aa0ba8022f",
}
INPUT = "a1668942c08828ea539ce3abc4f95eb901b1bf9762268c38c29164d81b33c211"
D = "mark-sheet"
A = c.BASE / D
W = c.HOME / D
R = Path("research/mark_sheet")
E = Path("equisymbol")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *files):
    tick = c.start()
    assert int(c.cost(tick)["memory.max"]) <= 8 << 30
    assert not path(stage).exists() and sys.flags.optimize == 0
    assert c.sha(A / "protocol.md") == PLAN and os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ) in ("-1", "")
    os.umask(0o077)
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    return tick, c.pins(
        [
            A / "protocol.md",
            R / "study.py",
            R / "__init__.py",
            "research/visual_dialogue/common.py",
            old.R / "study.py",
            old.R / "verify.py",
            old.R / "worker.py",
            E / "mark_sheet.py",
            E / "optical_scale.py",
            E / "turn_reader.py",
            E / "reading_session.py",
            E / "alphabet_attention.py",
            E / "visual_features.py",
            E / "follow_page.py",
            E / "direct_reader.py",
            "research/two_questions/reserve.py",
            "research/two_questions/emit.py",
            "research/turn_memory/delivery.py",
            *files,
        ]
    )


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def finish(stage, tick, bindings, **fields):
    c.verify(bindings)
    cost = c.cost(tick)
    assert cost["memory.swap.peak"] == "0"
    pin = c.save(path(stage), dict(stage=stage, bindings=bindings, cost=cost, **fields))
    read(stage, pin)
    print(stage, pin, flush=True)


def historical(network, receipt):
    assert V[network] == receipt
    d = old.read(network + "-verify", receipt)
    assert d["verified"] and d["qualified"] and d["source"] == INPUT
    (file,) = d["files"]
    parent, direct = c.consume(old.W / file, d["files"][file])
    assert (
        parent["signals"] == direct["signals"]
        and parent["tensors"] == direct["tensors"]
    )
    assert len(direct["signals"]) == 587
    return d, direct


def rows(d):
    (name,) = d["files"]
    return list(c.consume(W / name, d["files"][name]))
