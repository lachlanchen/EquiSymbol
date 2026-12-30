"""Derive the direct asset index from the complete deployment chain."""

import os
from pathlib import Path
import sys

from equisymbol import direct_reader as d
from equisymbol.quote_or_silence import DEEP, READER
from . import study as s
from .study import c


def local(p):
    return Path(os.path.normpath(p)).resolve().relative_to(s.REPOSITORY)


def catalog(network, pin):
    folder = s.GROUPS[network]
    receipt = c.read(c.BASE / folder / "release.json", pin)
    c.verify(receipt["bindings"])
    assert receipt["task"] == network and receipt["verified"]
    deployed = local(c.HOME / folder)
    if network == "cited":
        assert receipt["arm"] in ("flat", "root")
        deployed = deployed / receipt["arm"]
    rootfile = deployed / "reader.json"
    model = c.read(rootfile, receipt["reader"])
    cfg = model["weights"]
    assert (
        model["arm"] == d.SUPPORTED[network]
        and model["format"] == "EquiSymbol/TurnReader/1"
    )
    earlier = local(c.HOME / "reading-windows")
    prevfile = earlier / "release.json"
    joint = c.read(prevfile, cfg["joint"])
    deep = local(DEEP)
    structure = c.read(deep, READER)
    assert structure["eye"] == d.CAMERA_SHA and len(cfg["bank"]) == 8
    files = {}
    parts = {}
    previous = {}

    def add(path, sha, key="", legacy=False, size=None):
        path = local(path)
        assert c.sha(path) == sha
        if size is not None:
            assert path.stat().st_size == size
        info = dict(sha256=sha, bytes=path.stat().st_size)
        name = path.as_posix()
        assert name not in previous
        previous[name] = info
        if not legacy:
            files[name] = info
        if key:
            assert key not in parts and not legacy
            parts[key] = name

    add(rootfile, receipt["reader"], legacy=True)
    add(prevfile, cfg["joint"], legacy=True)
    add(deep, READER, legacy=True)
    add(earlier / "joint.safetensors", joint["arms"]["joint"]["state"], legacy=True)
    for name, ref in structure["alphabet"].items():
        add(name, ref["sha256"], size=ref["bytes"])
    for key, ref in structure["files"].items():
        necessary = key in ("phrases", "projection", "table")
        add(
            deep.parent / ref["path"],
            ref["sha256"],
            key if necessary else "",
            not necessary,
            size=ref["bytes"],
        )
    add(d.CAMERA, d.CAMERA_SHA, "glyph")
    add(c.HOME / "reading-reflow/region.safetensors", cfg["camera"], "line")
    add(deployed / (model["arm"] + ".safetensors"), cfg["state"], "state")
    for i, mark in enumerate(cfg["bank"]):
        add(c.HOME / "turn-memory/course" / f"bank-{i:02d}.eqg", mark, f"word{i}")
    assert set(parts) == d.PARTS
    item = dict(
        format=d.FORMAT,
        network=network,
        arm=model["arm"],
        reader=receipt["reader"],
        parts=parts,
        files=files,
    )
    return item, previous, rootfile


def main(network, pin):
    stage = network + "-build"
    t, b = s.begin(stage, s.R / "build.py", c.BASE / s.GROUPS[network] / "release.json")
    item, previous, rootfile = catalog(network, pin)
    old = sum(asset["bytes"] for asset in previous.values())
    only = sum(asset["bytes"] for asset in item["files"].values())
    assert only < old
    saved = s.path(network)
    touch = c.save(saved, item)
    assert d.read(saved, pin=touch) == item
    old_paths = {k: v for k, v in previous.items() if k not in item["files"]}
    b[str(saved)] = touch
    s.finish(
        stage,
        t,
        b,
        network=network,
        release=pin,
        original_manifest=str(rootfile),
        earlier=old_paths,
        reader=item["reader"],
        index=touch,
        original_bytes=old,
        direct_bytes=only + saved.stat().st_size,
        manifest_bytes=saved.stat().st_size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
