"""Return the best printed glyph with its actual score and a rival certificate.

Use the full frequency model for normalized probabilities. This path chooses
the largest *logit* directly, including ties that follow the four-term sum.
Images are independent 16 × 16 cells. A row is not a paragraph.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import torch
from . import stream_field_search as field
from . import stream_small_print as printer
from .stream_impressions import read_sheet, pack, AREA


@dataclass(frozen=True)
class Printed:
    input: bytes
    sheet: bytes
    cells: tuple[dict, ...]


class Press:
    """Select pictures without reconstructing a 48,348-entry distribution."""

    def __init__(self, model, backend):
        if model.model.training or not isinstance(backend, str):
            raise ValueError("Use an immutable printer")
        self.model = model
        self.assigned = model.model.direct.int().contiguous()
        self.device = self.assigned.device
        self.backend = backend
        if backend == "pairs" and self.device.type == "cpu":
            self.lookup = lambda x: field.cpu(x, self.assigned)
        elif self.device.type == "cuda" and backend in ("bound", "fused"):
            from .stream_field_cuda import CudaSearch, require

            method = CudaSearch(self.assigned)
            self.lookup = lambda x: require(method(x, backend == "bound"))
        else:
            raise ValueError("Choose CPU pairs or a GPU search on GPU weights")

    @classmethod
    def load(cls, backend="pairs", *, root=printer.ROOT):
        return cls(
            printer.load_printer(root=root, device="cpu" if backend == "pairs" else "cuda"), backend
        )

    @torch.inference_mode()
    def tensor(self, mark):
        m = self.model.model
        if m.training or mark.device != self.device or not 1 <= len(mark) <= 128:
            raise ValueError("Use resident weights with batches of one to 128 drawings")
        with torch.autocast(self.device.type, enabled=False):
            raw = m.components(m.features_of(mark)).float()
            selection = self.lookup(raw)
            return selection, selection.gather(self.model.pictures)

    @torch.inference_mode()
    def apply(self, sheet: bytes, *, batch=128):
        if not isinstance(batch, int) or isinstance(batch, bool) or not 1 <= batch <= 128:
            raise ValueError("Choose one to 128 drawings")
        raw = read_sheet(sheet).reshape(-1, AREA)
        pixels = []
        cells = []
        for chunk in raw.split(batch):
            r, ink = self.tensor(chunk.to(self.device))
            pixels.append(ink.cpu())
            counts, values = r.selection.tolist(), r.scores.tolist()
            for (winner, ties, worked, k), (value, unseen) in zip(counts, values, strict=True):
                if not (value > unseen and 1 <= ties <= worked <= field.SIZE):
                    raise ArithmeticError("No strict bound for this answer")
                cells.append(
                    dict(
                        winner=winner,
                        logit=value,
                        ties=ties,
                        examined=worked,
                        rank=k,
                        unseen_upper=unseen if unseen != float("-inf") else None,
                    )
                )
        output = torch.cat(pixels)
        png = pack(output[None])
        if not torch.equal(read_sheet(png).reshape(-1, AREA), output):
            raise ArithmeticError("Changed picture")
        return Printed(sheet, png, tuple(cells))


def main():
    p = argparse.ArgumentParser(
        description="Project generated stamps onto the learned physical alphabet."
    )
    p.add_argument("sheet", type=Path, help="single row of 16-pixel high grayscale PNG drawings")
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--backend", choices=("pairs", "fused", "bound"), default="pairs")
    p.add_argument("--batch", type=int, choices=(1, 128), default=128)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.sheet.stat().st_size > 3 << 20 or args.out.exists():
        p.error("Use a bounded sheet and new directory")
    press = Press.load(args.backend)
    result = press.apply(args.sheet.read_bytes(), batch=args.batch)
    data = {
        "decision": printer.DECISION,
        "backend": args.backend,
        "batch": args.batch,
        "original_sha256": sha256(result.input).hexdigest(),
        "printed_sha256": sha256(result.sheet).hexdigest(),
        "cells": result.cells,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "original.png").write_bytes(result.input)
    (args.out / "printed.png").write_bytes(result.sheet)
    (args.out / "scores.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
