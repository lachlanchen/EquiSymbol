"""Materialize only the development-authorized visual options, sharing all weight files."""

import os
from pathlib import Path
import sys
import time

from research.stream_writing_faces import PUB, LOCAL
from research.select_stream_brush import ADDRESS
from research.select_stream_packed import frozen
from research.train_stream_writing import PARENT
from research.stream_legend import write, sha, read
from research.emit_stream_inline import cpu, receipt
from radial.stream_ink_profile import load
from radial.stream_brush import FORMAT as DENSE
from radial.stream_packed_brush import FORMAT as PACKED

DEST = LOCAL / "profiles"
PLAN = PUB / "camera.md"
LIST = PUB / "profiles.json"
IMPLEM = (
    "radial/stream_ink_profile.py",
    "radial/stream_packed_brush.py",
    "radial/stream_brush.py",
    "radial/stream_brush_field.py",
    "radial/stream_brush_carrier.py",
    "radial/stream_feature_carrier.py",
    "radial/stream_feature_bridge.py",
    "research/export_stream_writing_camera.py",
)


def roots(option):
    paths, m, (label, second) = frozen(option)
    keep = ["parent"]
    if label != "parent":
        keep.append(label)
    if second:
        keep.append("refit")
    return paths, m, label, keep


def fingerprint(bridge, card):
    folder = card.parent
    info = read(card)
    model = bridge.camera.reader.model
    active = {k: v for k, v in model.state_dict().items()}
    grid = bridge.camera.reader.grid
    if hasattr(grid, "inverse"):
        active["inverse"] = grid.inverse
    return dict(
        file=str(card),
        sha256=sha(card),
        fingerprint=bridge.camera.layer.fingerprint.hex(),
        model=info["format"],
        continuous=info["parameters"],
        addresses=info.get("addresses", 0),
        weights=(folder / "encoder.safetensors").stat().st_size,
        deployed=sum((folder / key).stat().st_size for key in [card.name, *info["files"]]),
        tensor_bytes=sum(t.element_size() * t.numel() for t in active.values()),
        tensor_elements=sum(t.numel() for t in active.values()),
        threshold=info["threshold"],
    )


def recover(pin):
    if not __debug__ or not pin or pin != sha(LIST):
        raise ValueError("wrong profile set")
    doc = read(LIST)
    assert sha(PLAN) == doc["plan"] and doc["programs"] == {k: sha(k) for k in IMPLEM}
    paths, metrics, key, keep = roots(doc["option"])
    assert list(doc["profiles"]) == keep and doc["selected"] == key
    for m, record in doc["profiles"].items():
        config = Path(record["file"])
        sensor = load(config, record["sha256"])
        assert (config.parent / "encoder.safetensors").samefile(paths[m])
        assert record["threshold"] == metrics[m]["threshold"]
        assert record == fingerprint(sensor, config)
        del sensor
    return doc


def link(src, dst):
    if dst.exists():
        if not dst.samefile(src):
            raise FileExistsError(dst)
    else:
        os.link(src, dst)


def main(option, plan):
    cg = cpu()
    start = time.perf_counter()
    assert __debug__ and sha(PLAN) == plan and not LIST.exists() and sha(ADDRESS) == PARENT
    paths, metrics, selected, keep = roots(option)
    profiles = {}
    for m in keep:
        if m == "parent":
            card = ADDRESS
        else:
            folder = DEST / m
            folder.mkdir(parents=True, exist_ok=True)
            card = folder / "reader.json"
            link(paths[m], folder / "encoder.safetensors")
            link(ADDRESS.parent / "names.json", folder / "names.json")
            description = dict(
                format=PACKED if m == "refit" else DENSE,
                width=128,
                classes=24956,
                threshold=metrics[m]["threshold"],
                approved=True,
                option=option,
                route=m,
                parameters=1675054 if m == "refit" else 4803886,
                addresses=798592 if m == "refit" else 0,
                files={k: sha(folder / k) for k in ("names.json", "encoder.safetensors")},
            )
            if card.exists():
                assert read(card) == description
            else:
                write(card, description)
        bridge = load(card, sha(card))
        entry = fingerprint(bridge, card)
        assert entry["continuous"] == sum(t.numel() for t in bridge.camera.reader.model.parameters())
        assert entry["threshold"] == metrics[m]["threshold"]
        profiles[m] = entry
        del bridge
    write(
        LIST,
        dict(
            option=option,
            plan=plan,
            selected=selected,
            programs={k: sha(k) for k in IMPLEM},
            profiles=profiles,
            cost=receipt(cg, start),
        ),
    )
    assert recover(sha(LIST)) == read(LIST)
    print("profiles", sha(LIST), keep)


if __name__ == "__main__":
    main(*sys.argv[1:])
