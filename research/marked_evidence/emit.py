"""Obtain every reply and the location law, prior to evidence decoding."""

import sys
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile
import torch

from research.turn_memory import emit as old
from . import study as s
from .study import c, previous
from research.turn_memory.emit import live, sync, warmup, streams, Payloads


def bindings():
    return [
        *old.bindings(),
        s.R / "emit.py",
        s.R / "train.py",
        s.INK,
        previous.path("seal"),
        previous.path("read-words"),
        *[s.path(name) for name in s.TREATMENTS],
    ]


def inputs(pin, pins):
    prev = previous.read("seal", pin)
    assert prev["verified"] and set(prev["runs"]) == set(old.POLICIES)
    original = previous.read("read-words", prev["runs"]["words"])
    parent = previous.read("words", original["parents"][1])
    assert parent["course"] == original["course"] == prev["course"]
    origin, files = old.model_inputs(original["course"], original["parents"])
    assert origin["words"] == original["weights"]
    parts = {"words": origin["words"]}
    for j, (arm, sha) in enumerate(zip(s.TREATMENTS, pins, strict=True)):
        reader = s.read(arm, sha)
        assert (
            reader["pin"] == original["parents"][1]
            and reader["previous"] == list(pins[:j])
            and reader["verified"]
            and reader["initial"] == parent["initial"]
            and reader["parameters"] == parent["parameters"]
            and reader["course"] == original["course"]
            and reader["plan"] == parent["plan"]
        )
        files[str(s.path(arm))] = sha
        for k, v in reader["files"].items():
            files[str(s.W / k)] = v
        part = reader["files"][arm + "/words.safetensors"]
        assert all(item["state"] != part for item in parts.values())
        parts[arm] = dict(origin["words"], state=part)
    files[str(previous.path("seal"))] = pin
    files[str(previous.path("read-words"))] = prev["runs"]["words"]
    c.verify(files)
    return parts, files, original


def main(arm, pin, *pins):
    assert arm in s.TREATMENTS and __debug__
    name = "read-" + arm
    t, b = s.begin(name, *bindings(), gpu=True)
    weights, add, original = inputs(pin, pins)
    c.verify(add)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meter = s.energy.energy()
    start = perf_counter()
    model = live.Reader.restore(
        device="cuda:0", graphs=True, root=s.W / arm, arm="words", **weights[arm]
    )
    sync()
    restore = perf_counter() - start
    first = warmup(model)
    target = s.W / name
    assert not target.exists()
    info = {}
    files = {}
    print(arm, "restored", restore, first["capture"], flush=True)
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp) / name
        root.mkdir()
        with ZipFile(root / "packets.zip", "x", allowZip64=True) as archive:
            save = Payloads(archive)
            for mode in s.MEDIA:
                k = mode + ".jsonl.gz"
                files[name + "/" + k] = c.rows(
                    root / k, streams(model, mode, save, info)
                )
        files[name + "/packets.zip"] = c.sha(root / "packets.zip")
        size = sum(x.stat().st_size for x in root.iterdir())
        assert sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file()) < 23 << 30
        root.rename(target)
    sync()
    s.finish(
        name,
        t,
        b | add,
        board=meter,
        arm=arm,
        baseline=pin,
        course=original["course"],
        parents=list(pins),
        weights=weights[arm],
        load=restore,
        graphs=len(model.system.attention.buffers),
        first=first,
        files=files,
        profile=info,
        unique=len(save.seen),
        raw=save.size,
        bytes=size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
