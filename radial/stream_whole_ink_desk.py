"""Restore an anonymous printer. Opt in to interpretation after pictures are available."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType

import torch
from safetensors.torch import load_file

from . import stream_cursive_desk as previous
from .stream_selection_base import ROOT, asset
from . import stream_whole_ink as ink
from .stream_whole_ink import DOC, LOCAL

w = previous.w
Window = previous.Window


def release(arm, pin, *, root=ROOT, file=None):
    if arm != "whole":
        raise ValueError("Use the whole-picture release")
    root = Path(root).resolve()
    spec = json.loads(asset(root, DOC / "fit.json", pin).read_bytes())
    setup = json.loads(asset(root, DOC / "schedule.json", spec["schedule"]).read_bytes())
    keep = spec["selected"]
    name = f"writer-{spec['steps']:06}.safetensors"
    if (
        spec["steps"] <= 0
        or spec["steps"] != keep["step"]
        or keep["file"] != name
        or setup["selection"]["updates"] != spec["steps"]
        or spec["design"] != ink.PLAN
        or spec["arm"] != arm
        or spec["initial_seed"] != previous.SEED
        or spec["batches"] != w.BATCHES
        or spec["reader_parameters_during_fit"] != 0
        or spec["parameters"]["total"] != 544774
        or any(
            setup[k] != spec[k]
            for k in (
                "arm",
                "design",
                "sheet",
                "atlas",
                "batches",
                "parameters",
                "initial_seed",
                "replay",
                "control",
                "encoder",
            )
        )
    ):
        raise ValueError("Require terminal training record")
    return asset(root, LOCAL / "training" / name if file is None else file, keep["weights"]), spec


class Writer(previous.Writer):
    """Generation never opens the label table. Feed pixels back between decisions."""

    @classmethod
    def load(cls, arm, pin, *, root=ROOT, file=None, images=None, device="cpu"):
        path, spec = release(arm, pin, root=root, file=file)
        bank = ink.read_pictures(spec["atlas"], root=root, file=images)
        model = ink.Writer(bank)
        model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
        if asdict(model.cfg) != spec["settings"] or model.sizes() != spec["parameters"]:
            raise ValueError("Mismatched printer")
        return cls(model.requires_grad_(False).eval().to(device), spec)

    def read(self, png):
        raise ValueError("Choose an interpreter after the picture is written")


class Unique:
    """An exact image lookup. Missing and multiply named images remain opaque.

    Identity is tested on all bytes. The reverse table is built only after
    the ink has been frozen. A binary eligibility flag is not calibrated.
    """

    def __init__(self, bank, reverse):
        if (
            bank.device.type != "cpu"
            or bank.dtype != torch.uint8
            or bank.ndim != 2
            or bank.shape != (len(reverse), 256)
            or reverse.ndim != 1
            or reverse.dtype != torch.int32
            or (reverse < -1).any()
            or (reverse >= 0x110000).any()
            or ((reverse >= 0xD800) & (reverse < 0xE000)).any()
        ):
            raise ValueError("Invalid stamp-to-scalar projection")
        pairs = {}
        for raw, c in zip(bank.numpy(), reverse.tolist(), strict=True):
            data = raw.tobytes()
            if data in pairs:
                raise ValueError("Duplicate stamp")
            pairs[data] = None if c < 0 else chr(c)
        self.pairs = MappingProxyType(pairs)

    @classmethod
    def load(cls, pin, *, root=ROOT, images=None, table=None):
        root = Path(root).resolve()
        a = json.loads(asset(root, DOC / "atlas.json", pin).read_bytes())
        stamps = ink.read_pictures(pin, root=root, file=images)
        record = asset(root, LOCAL / "teacher.safetensors" if table is None else table, a["teacher"])
        data = load_file(str(record), device="cpu")
        reverse = data["unambiguous"]
        if (reverse >= 0).sum() != a["singletons"]:
            raise ValueError("Unexpected number of named images")
        return cls(stamps, reverse)

    def project(self, png):
        return tuple(self.pairs.get(x.tobytes()) for x in w.visual.read_sheet(png).cpu().numpy())

    def read(self, png):
        """The common score interface uses the object replacement mark for a hole."""
        symbols = self.project(png)
        return w.visual.TextView(
            tuple(ord(x) if x is not None else 0xFFFC for x in symbols),
            tuple(0.0 if x is not None else -float("inf") for x in symbols),
            sha256(png).hexdigest(),
        )
