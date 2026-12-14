"""Compare the original model's stamps with its optional whole-shape prints.

Supply only the original page and the intended gaps. The two views always
agree at all other positions, including cells without a character name.
"""

from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .stream_selection_base import ROOT, asset
from . import stream_page_fill as fill
from .stream_impressions import Images, Printer, Sharpen, AREA, SIZE, Impression

RECORDS = fill.ROOT_DOC / "impressions"
HOME = fill.FILE.parent.parent / "impressions"
SOURCE = "00599d9fbd2808e180daa25a6fddaa386bfbe28fc0409efe0e6ec4dee46a3c3f"


def decision(root, pin):
    """Bind the optional model to a terminal comparison and the same painter."""

    def load(name, sha):
        return json.loads(asset(root, RECORDS / (name + ".json"), sha).read_bytes())

    run = load("result", pin)
    rules = run["criteria"]
    mode = rules["learned"]
    if (
        mode not in ("dense", "compact")
        or rules["eligible"] is not True
        or rules["useful"][mode] is not True
        or (mode == "compact" and rules["competitive"] is not True)
    ):
        raise ValueError("The comparison did not authorize this print view")
    chain = load("freeze", run["freeze"])["bindings"]
    fit = load("fit-" + mode, chain["pins"][mode])
    preflight = load("preflight", fit["preflight"])
    training = fit["training"]
    page = json.loads(asset(root, fill.ROOT_DOC / "ink-replay.json", fill.RELEASE).read_bytes())
    if not (
        chain["parent"] == page["fit"]
        and chain["archive"] == fit["preflight"]
        and chain["panel"] == preflight["bindings"]["panel"] == SOURCE
        and chain["bank"] == preflight["files"]["bank.u8"]["sha256"]
        and training["arm"] == mode
        and training["steps"] == preflight["archive"]["updates"] == 16384
        and training["discarded"] is False
        and preflight["archive"]["entries"] == SIZE
    ):
        raise ValueError("Mismatched page and print assets")
    return mode, fit, chain["bank"], preflight["archive"]["bank"]


def load_printer(pin, *, root=ROOT, device="cpu", weights=None, bank=None):
    root = Path(root).resolve()
    mode, fit, digest, order = decision(root, pin)
    raw = asset(root, HOME / "training/bank.u8" if bank is None else bank, digest)
    if raw.stat().st_size != SIZE * AREA:
        raise ValueError("Unexpected print bank length")
    tiles = torch.frombuffer(bytearray(raw.read_bytes()), dtype=torch.uint8).view(SIZE, AREA)
    pictures = Images(tiles.to(device))
    if pictures.fingerprint != order:
        raise ValueError("Bank addressing changed")
    path = asset(root, HOME / (mode + ".safetensors") if weights is None else weights, fit["weights"])
    model = Sharpen(mode)
    model.load_state_dict(load_file(str(path)), strict=True)
    if model.sizes() != fit["training"]["parameters"]:
        raise ValueError("The classifier layout changed")
    return Printer(model.requires_grad_(False).eval().to(device), pictures)


@dataclass(frozen=True)
class Comparison:
    raw: fill.Drawing
    printed: fill.Drawing
    selection: Impression


class PairedFill:
    def __init__(self, artist, printer):
        self.artist = artist
        self.printer = printer

    @classmethod
    def load(cls, pin, *, root=ROOT, device="cpu", weights=None, bank=None, page_weights=None):
        printer = load_printer(pin, root=root, device=device, weights=weights, bank=bank)
        painter = fill.Restorer.load(root=root, device=device, file=page_weights)
        return cls(painter, printer)

    def render(self, page, holes):
        indices = fill.validate(holes, len(page))
        if not indices:
            raise ValueError("Specify gaps to predict. Original cells cannot be reprinted")
        raw = self.artist.render(page, indices)
        if raw.order != indices or raw.length != len(page):
            raise ArithmeticError("Unexpected drawing addresses")
        selected = self.printer.apply(raw.marks)
        if selected.original != raw.marks:
            raise ArithmeticError("Missing raw stamps")
        printed = fill.Drawing(selected.printed, indices, len(page))
        return Comparison(raw, printed, selected)
