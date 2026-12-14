"""A strictly physical output interface for the conditional writer.

A proposal must have become a row of 8-bit ink before either renderer can
look at it. The winning row selects *only* a picture. The standard writer
decides which of those pictures to use, and keeps every lifted original.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from .stream_picture_check import Dictionary
from .stream_selection_base import asset, ROOT
from .stream_scalar import RADIX, split

FOLDER = Path(".local/stream-v1/reading-layer")
CARDS = {
    FOLDER
    / "observations/fit.safetensors": "78b1de3aa8dbfbc8c27eb16f77d6fc30d51ecddd5a8f5737340fd2448f04dba2",
    FOLDER / "sources/alphabet.txt": "a67e4f67d45be272f0edbac49212dbb57aa12137e2c28f58e0ca1260ea83554f",
}
MODES = ("distance", "address")


def standard(device="cpu", *, root=ROOT):
    paths = [asset(Path(root).resolve(), p, h) for p, h in CARDS.items()]
    text = paths[1].read_bytes().decode("utf-8")
    if len(text) != len(set(text)) or len(text) != 34840:
        raise ValueError("Changed alphabet")
    with safe_open(paths[0], "pt", device="cpu") as handle:
        # First face, no distortion. Identical to teacher print feedback.
        style = handle.get_slice("style")[0].long()
        if style.shape != (len(text),) or style.min() < 0:
            raise ValueError("Misaligned bank")
        bank = handle.get_slice("frozen")[0, :, 128:].index_select(0, style)
    if bank.shape != (len(text), 256) or not ((bank >= 0) & (bank <= 1)).all():
        raise ValueError("Invalid ink")
    return text, (bank.float() * 255).round().to(device=device, dtype=torch.uint8)


@dataclass(frozen=True)
class Pick:
    mark: torch.Tensor
    row: torch.Tensor
    ties: torch.Tensor


class Renderer:
    def __init__(self, bank, alphabet=None, reader=None):
        if bank.dtype != torch.uint8 or bank.ndim != 2 or bank.shape[1] != 256 or len(bank) < 2:
            raise ValueError("Supply at least two byte images")
        self.bank = bank.detach().clone()
        self.mode = "distance" if reader is None else "address"
        if self.mode == "distance":
            if alphabet is not None:
                raise ValueError("Pure pixel mode takes no labels")
            self.compare = Dictionary(self.bank)
        else:
            if (
                reader.training
                or not isinstance(alphabet, str)
                or len(set(alphabet)) != len(alphabet)
                or len(alphabet) != len(bank)
            ):
                raise ValueError("Require unique addresses and an evaluation interpreter")
            self.reader = reader
            self.digits = torch.tensor(
                [split(ord(c)) for c in alphabet], device=bank.device, dtype=torch.long
            ).T.contiguous()

    @torch.inference_mode()
    def pick(self, marks):
        if (
            marks.dtype != torch.uint8
            or marks.ndim != 2
            or marks.device != self.bank.device
            or not marks.numel()
            or marks.size(1) != 256
        ):
            raise ValueError("Use complete marks in the bank device's byte format")
        if self.mode == "distance":
            hit = self.compare.nearest(marks)
            ids, ties = hit.index, hit.ties
        else:
            with torch.autocast(marks.device.type, enabled=False):
                logits = self.reader(marks.float() / 255.0).float()
                if logits.shape != (len(marks), sum(RADIX)):
                    raise ValueError("Incompatible spelling layer")
                torch._assert_async(torch.isfinite(logits).all(), "Nonfinite address scores")
                a, b, c = [
                    x.index_select(1, y)
                    for x, y in zip(logits.split(RADIX, -1), self.digits.unbind(0), strict=True)
                ]
                total = (a + b) + c
                torch._assert_async(torch.isfinite(total).all(), "Nonfinite atlas scores")
                score, ids = total.max(1)
                ties = total.eq(score[:, None]).sum(1)
        return Pick(self.bank.index_select(0, ids), ids, ties)


class ProjectedPaint(nn.Module):
    """Wrap an inference-only raster head. No lookup ID reaches the cache."""

    def __init__(self, base, renderer, *, keep=False):
        super().__init__()
        if base.training:
            raise ValueError("Only wrap a frozen head")
        self.base = base
        self.renderer = renderer
        self.ledger = [] if keep else None
        self.eval()

    def forward(self, x):
        if self.training or self.base.training:
            raise ValueError("Only render during inference")
        proposal = self.base(x)
        if proposal.shape[-1] != 256:
            raise ValueError("Need a 16 by 16 proposal")
        with torch.inference_mode():
            t = proposal.float()
            torch._assert_async(((t >= 0) & (t <= 1)).all(), "Nonfinite or impossible ink")
            raw = (t * 255).round().byte().reshape(-1, 256)
            result = self.renderer.pick(raw)
            if self.ledger is not None:
                self.ledger.append((raw, result))
            return (result.mark.float() / 255.0).view_as(t)


def attach(writer, mode, reader=None, *, root=ROOT, keep=False):
    """Configure a newly restored Writer in place. The setting is fixed per request."""
    if (
        mode not in MODES
        or (mode == "address") != (reader is not None)
        or isinstance(writer.model.paint, ProjectedPaint)
        or writer.model.training
    ):
        raise ValueError("Supply a fresh writer and a renderer with its required dependencies")
    text, bank = standard(writer.device, root=root)
    painter = ProjectedPaint(
        writer.model.paint, Renderer(bank, text if reader is not None else None, reader), keep=keep
    )
    writer.model.paint = painter
    return painter
