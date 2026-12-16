"""Compile one selected state without carrying dormant checkpoint alternatives."""

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os

import torch
from safetensors.torch import load, save

from equisymbol import visual_system as m


@dataclass(frozen=True)
class File:
    path: Path
    pin: str

    def bytes(self):
        return m.checked(self.path, self.pin)


@dataclass(frozen=True)
class Sources:
    parent: File
    reader: File
    writer: File
    camera: File
    drawing: File | None = None
    optical: File | None = None


def decode(archive, expected=None):
    raw = archive.bytes()
    state = load(raw)
    if expected is not None:
        n = int.from_bytes(raw[:8], "little")
        meta = json.loads(raw[8 : n + 8]).get("__metadata__")
        if meta != expected:
            raise ValueError("Unverified training dependency in " + archive.path.name)
    return state


def assemble(original, selected, drawing, route):
    """Two disjoint edits. The ordinary readout cannot see new drawing weights."""
    core = {k: t for k, t in original.items() if m.partition(k) == "shared"}
    if selected.keys() != original.keys() or any(
        m.partition(k) != "spans" and m.signature({k: t}) != m.signature({k: selected[k]})
        for k, t in original.items()
    ):
        raise ValueError("The continuation altered an unassigned weight")
    if route == "shared":
        if drawing is not None:
            raise ValueError("Unused drawing weights")
        return dict(selected), m.signature(core)
    expected = {k for k in original if m.partition(k) == "drawing"}
    if route == "recall":
        expected.add("gains")
    if route not in ("canvas", "recall") or drawing is None or drawing.keys() != expected:
        raise ValueError("Unexpected restoration tensors")
    return {**selected, **drawing}, m.signature(core)


def signatures(state):
    out = {}
    owners = {}
    for group, tensors in state.items():
        for k, t in tensors.items():
            key = group + "." + k
            if key in out or not torch.isfinite(t).all():
                raise ValueError("Duplicate or nonfinite " + key)
            if t.numel():
                addr = t.untyped_storage().data_ptr()
                if addr in owners:
                    raise ValueError("Duplicated storage: " + owners[addr] + ", " + key)
                owners[addr] = key
            out[key] = t.contiguous()
    return out


def package(dst, cfg, files):
    if (
        (cfg.spans == "original") != (files.parent.pin == files.reader.pin)
        or (cfg.drawing == "shared") != (files.drawing is None)
        or cfg.reuse != (files.optical is not None)
    ):
        raise ValueError("Inconsistent sources")
    base = decode(files.parent)
    chosen = base if files.parent == files.reader else decode(files.reader)
    replacement = decode(files.drawing) if files.drawing else None
    reader, shared = assemble(base, chosen, replacement, cfg.drawing)
    pen_meta = {
        "guided": None,
        "context": {"schema": m.context_writing.VERSION, "view": "context", "reader": files.parent.pin},
        "folded": {"schema": m.folded_writing.VERSION, "reader": files.parent.pin},
    }[cfg.pen]
    grouped = dict(reader=reader, pen=decode(files.writer, pen_meta))
    if cfg.scanner == "joint":
        grouped["joint"] = decode(files.camera, {"learning": "joint", "context": files.parent.pin})
    elif files.camera.pin != m.PREDICT[1] or not files.camera.bytes():
        raise ValueError("Invalid camera")
    state = signatures(grouped)
    tensors = m.blocks(state)
    if tensors["shared"] != shared:
        raise ValueError("Encoder changed while packing")
    assets = {k: f.pin for k, f in vars(files).items() if f is not None}
    eye = m.reading.camera(device="cpu")
    assets["eye"] = m.signature(eye.state_dict())
    raw = save(state)
    body = dict(
        format=m.FORMAT,
        configuration=asdict(cfg),
        inventory=cfg.inventory(),
        state=m.digest(raw),
        sources=assets,
        blocks=tensors,
        shared=shared,
    )
    blob = (json.dumps(body, sort_keys=True, indent=2) + "\n").encode()
    dst = Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as squash:
        folder = Path(squash) / "model"
        folder.mkdir()
        (folder / "state.safetensors").write_bytes(raw)
        (folder / "model.json").write_bytes(blob)
        if files.optical:
            os.link(files.optical.path, folder / "optical.bin")
            m.checked(folder / "optical.bin", files.optical.pin)
        if dst.exists():
            raise FileExistsError(dst)
        folder.rename(dst)
    return m.digest(blob)
