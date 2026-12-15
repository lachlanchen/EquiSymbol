"""Portable weight-only printer. Open the projection only after emitting a drawing."""

from functools import cached_property
from pathlib import Path

from ..stream_selection_base import ROOT, asset
from ..stream_whole_ink import read_pictures
from ..stream_whole_ink_desk import Writer, Window, Unique
from .writing import FIT, WholeInk

FILES = Path("models/glyph-stream/pen")
INVERSE = "54dda71bb430e8b860558e00f0adf7ab6f62d3b97ba5d76f03668acf5a502979"


class Printer(WholeInk):
    def __init__(self, *, device="cpu"):
        self.writer = Writer.load(
            "whole", FIT, file=FILES / "writer.safetensors", images=FILES / "paint.u8", device=device
        )
        self.camera = Window()

    @cached_property
    def stamps(self):
        import torch
        import numpy as np

        projection = asset(ROOT, FILES / "unambiguous.i32", INVERSE).read_bytes()
        reverse = np.frombuffer(projection, dtype="<i4").astype(np.int32, copy=True)
        bank = read_pictures(self.writer.spec["atlas"], file=FILES / "paint.u8")
        if (reverse >= 0).sum() != 37515:
            raise ValueError("Printer reverse table does not match the release")
        return Unique(bank, torch.from_numpy(reverse)).pairs
