"""Predict covered page embeddings. Predictions never evaluate the target network.

The model can be coupled to a visual reader using .reader(), which drops the
training-only predictor, teacher, training state and Torch dependency at inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

import torch
from safetensors.torch import load as load_tensor, save as tensor_bytes

from .prediction import Predictor, masked_states, cosine
from .language import Model, Input
from ..stream_folio import Folio, Glyph
from ..stream_glance import Selector
from ..stream_glance_reader import Reader as Sensor
from ..stream_visual_quotation import blank_question

ROOT = Path(__file__).resolve().parents[2]
REGISTRATION = "e1bff2f08ec2f840e9fd71f83ffae28e01d1173b10f0cd02b7e0be8f11eff2bc"
FIRST = "5891d49416692992c05b732b7335224c9821fa1c656d54452a351d45f5e93a18"


def verified(file, pin, limit):
    if not pin or len(pin) != 64:
        raise ValueError("Pass the external SHA-256 digest")
    with Path(file).open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit or sha256(data).hexdigest() != pin:
        raise ValueError("Model digests disagree")
    return data


def skeleton():
    with torch.random.fork_rng(devices=[]):
        return Predictor(Selector("shift"))


def cover(length, sites):
    keep = tuple(sites)
    if (
        not keep
        or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < length for i in keep)
        or len(set(keep)) != len(keep)
    ):
        raise ValueError("Need distinct zero-based source coordinates")
    return keep


@dataclass(frozen=True)
class Field:
    """Rows follow source addresses in the requested order. No character dictionary is involved."""

    positions: tuple[int, ...]
    values: torch.Tensor

    def __post_init__(self):
        if (
            self.values.ndim != 2
            or self.values.shape[0] != len(self.positions)
            or not torch.isfinite(self.values).all()
        ):
            raise ValueError("Expected a finite matrix with one vector per address")

    def compare(self, other):
        if self.positions != other.positions or self.values.shape != other.values.shape:
            raise ValueError("Compare like addresses and dimensions")
        return cosine(self.values, other.values.to(self.values.device))


class Context:
    """One trained page encoder with optional masks and an optional moving target.

    With the primary Effect fit predict() estimates the change caused by showing
    the question, including visual match effects. It does not predict a name.
    .predict() can operate on a page containing only placeholders at those sites.
    """

    def __init__(self, modules, *, target=True, mode="effect", layer=None, device="cpu"):
        self.mode = mode
        self._student = modules.reader
        self._head = modules.head
        self._teacher = modules.target if target else None
        for net in (self._student, self._head, self._teacher):
            if net is not None:
                net.requires_grad_(False).eval().to(device)
        self._sensor = Sensor(self._student)
        self.input = Input() if layer is None else layer

    @classmethod
    def trained(cls, name="effect-604107", pin=None, *, root=ROOT, **kwargs):
        """Restore a complete registered terminal research model on the training machine."""
        from io import BytesIO

        if name == "effect-604107" and pin is None:
            pin = FIRST
        if Path(name).name != name or ".." in name or not name:
            raise ValueError("Choose one installed model")
        fit = json.loads(
            verified(Path(root) / "evidence/stream-v1/jepa/fits" / (name + ".json"), pin, 1 << 20)
        )
        if (
            fit["name"] != name
            or fit["registration"] != REGISTRATION
            or fit["total"] != fit["steps"]
            or fit["parameters"]["total"] != 381666
        ):
            raise ValueError("Expected the terminal fit")
        folder = Path(root) / ".local/stream-v1/jepa/fits" / name
        info = json.loads(verified(folder / "cursor.json", fit["cursor"], 4096))
        if (
            info["step"] != fit["steps"]
            or info["file"] != f'recovery-{fit["steps"]}.pt'
            or info["checkpoint"] != fit["checkpoint"]
        ):
            raise ValueError("Checkpoint and fit differ")
        data = verified(folder / info["file"], fit["checkpoint"], 20 << 20)
        full = torch.load(BytesIO(data), weights_only=True, map_location="cpu")
        if full["state"]["step"] != fit["steps"] or full["state"]["job"] != info["job"]:
            raise ValueError("Checkpoint reached a different update")
        net = skeleton()
        net.load_state_dict(full["net"], strict=True)
        original = load_tensor(verified(folder / "weights.safetensors", fit["weights"], 4 << 20))
        student = net.reader.state_dict()
        if student.keys() != original.keys() or any(
            not torch.equal(v, student[k]) for k, v in original.items()
        ):
            raise ValueError("Backbone changed during export")
        return cls(net, mode=name.split("-")[0], **kwargs)

    def package(self, *, prediction=True):
        """Export just the reader, or reader and predictor in one safetensors file."""
        items = {k: v.detach().cpu().contiguous() for k, v in self._student.state_dict().items()}
        if prediction:
            items.update(
                {
                    "predict." + k: v.detach().cpu().contiguous()
                    for k, v in self._head.state_dict().items()
                }
            )
        return tensor_bytes(items)

    @classmethod
    def load(cls, file, pin, *, mode="effect", **kwargs):
        """Restore a compact package. No teacher or optimizer is required."""
        t = load_tensor(verified(file, pin, 4 << 20))
        network = skeleton()
        head = {k[8:]: t.pop(k) for k in tuple(t.keys()) if k.startswith("predict.")}
        if not head:
            raise ValueError("The file has no prediction head")
        network.head.load_state_dict(head, strict=True)
        network.reader.load_state_dict(t, strict=True)
        return cls(network, target=False, mode=mode, **kwargs)

    def reader(self):
        """Use just the visual weights with the CPU span kernel and exact-address transport."""
        from ..stream_glance_cpu import Reader as Eye
        from ..continuous_page import Reader

        state = {k: v.detach().cpu().numpy() for k, v in self._student.state_dict().items()}
        return Model(reader=Reader(Eye(state)), layer=self.input)

    def _page(self, q, p, indices=()):
        q = self.input.stream(q).visual
        p = self.input.stream(p).visual
        if indices:
            # Remove raw marks before any visual measurement, even if match extraction changes in a new sensor.
            replacements = set(indices)
            white = Glyph(1, 1, b"\xff" * 4)
            p = Folio(tuple(white if i in replacements else g for i, g in enumerate(p.cells)))
        view = self._sensor.observe([(q, p)])
        return len(q), len(p), (view.page, view.bank)

    @torch.inference_mode()
    def predict(self, question, source, sites, *, erased=False):
        """Use only the student and predictor. Omitted ink need not be available."""
        s = self.input.stream(source)
        at = cover(len(s), sites)
        offset, _, (page, pixels) = self._page(question, s, at)
        if erased:
            page = blank_question(page)
        indices = [offset + i for i in at]
        mask = torch.zeros_like(page[0], dtype=torch.bool)
        mask[0, indices] = True
        context = masked_states(self._student, page, pixels, mask)
        pred = self._head(context[0, indices])
        return Field(at, pred)

    @torch.inference_mode()
    def encode(self, question, source, *, kind="effect", teacher=False):
        """Inspect each source position on an intact page. Never called by predict()."""
        net = self._teacher if teacher else self._student
        if net is None:
            raise ValueError("The compact model contains no moving target")
        offset, n, (page, pixels) = self._page(question, source)
        if kind not in ("effect", "whole", "erased"):
            raise ValueError("Use effect, whole or erased")
        if kind != "erased":
            h = net.states(page, pixels)[0, offset : offset + n].float()
        if kind != "whole":
            baseline = net.states(blank_question(page), pixels)[0, offset : offset + n].float()
            h = baseline if kind == "erased" else h - baseline
        return Field(tuple(range(n)), h)
