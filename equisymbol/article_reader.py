"""Score the whole pictured page conditional on a quotation existing."""

from dataclasses import replace
import json
from pathlib import Path

import torch
from safetensors.torch import load

from . import turn_reader as t
from .window_reader import combine

DEFAULT = t.ws.DEFAULT.parent / "article-views"


class Session:
    def __init__(self, session):
        self.session = session

    def ask(self, question):
        r = self.session.ask(question)
        best = combine(r.observation.windows, r.question, r.views)
        if (r.output.left, r.output.right) != (best.left, best.right):
            raise ArithmeticError("The quotation changed while conditioning")
        # Remove the common null normalizer without dividing by 1-P(null).
        return replace(r, output=replace(r.output, probability=best.conditional))


class Article:
    """A single quotation. Selecting a quotation does not verify its premise."""

    def __init__(self, reader):
        self.reader = reader
        self.system = reader.system
        self.gap = reader.gap

    @classmethod
    @torch.inference_mode()
    def restore(cls, weights, *, state=None, arm="Across", root=DEFAULT):
        if arm not in ("Inside", "Across", "Joint") or (arm == "Joint") != (
            state is None
        ):
            raise ValueError("An original reader or a fitted page reader is required")
        reader = t.Reader.restore(
            root=root, arm="joint", state=None, device="cpu", graphs=False, **weights
        )
        net = reader.system.attention.scorer
        if state:
            net.load_state_dict(
                load(t.checked(Path(root) / (arm + ".safetensors"), state)), strict=True
            )
        net.requires_grad_(False).eval()
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise ArithmeticError("Invalid model")
        return cls(reader)

    @classmethod
    def load(cls, sha256, *, root=DEFAULT):
        meta = json.loads(t.checked(Path(root) / "release.json", sha256))
        if (
            meta.get("format") != "EquiSymbol/Article/1"
            or meta["reader"]["arm"] != "Across"
        ):
            raise ValueError("Unexpected article release")
        return cls.restore(**meta["reader"], root=root)

    def open(self, page):
        return Session(self.reader.open(page))
