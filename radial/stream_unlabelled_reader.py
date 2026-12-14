"""Read photographed glyphs without requiring a character inventory."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import torch
from safetensors.torch import load_file

from .stream_attention_transfer import Page, Selector, positions, SIDE
from .stream_image_pointer import INTERVAL
from .stream_passage_pointer import table, decisions, Reader as WithTransport
from .stream_selection_base import asset, ROOT
from .stream_reading_pixels import glyph_views, coarse
from .stream_typebank import embed, Matcher
from .stream_visual_answer import output
from .stream_edges import Edges
from .stream_folio import Folio

CAMERA = Path("models/glyph-stream/reading/cuts/eye.safetensors")
CAMERA_SHA = "12e472308f02e97d92c33046f3c400cbae35c54e593b1276cfe86f2b9949d11e"
PROTOCOL = Path("evidence/stream-v1/visual-selection/attention/transfer")


@dataclass(frozen=True)
class Input:
    page: Page
    bank: torch.Tensor


@dataclass(frozen=True)
class Raw:
    """The original shape sequence and its relative address, before any text conversion."""

    visual: Folio
    edges: bytes
    left: int
    probability: float
    runner_up: float | None


def camera(root=ROOT, device="cpu"):
    eye = Matcher.restore(Path(root) / CAMERA, CAMERA_SHA).net
    return eye.requires_grad_(False).eval().to(device)


def restore(arm, pin, root=ROOT, device="cpu", file=None):
    layer = Selector(arm)
    root = Path(root).resolve()
    spec = json.loads(asset(root, PROTOCOL / f"fit-{arm}.json", pin).read_bytes())
    if (
        spec["version"] != "glyphs/1"
        or spec["arm"] != arm
        or spec["updates"] != 13575
        or spec["dimensions"] != layer.dimensions()
    ):
        raise ValueError("Unrecognized visual selector")
    weights = asset(root, spec["file"] if file is None else file, spec["weights"])
    layer.load_state_dict(load_file(str(weights)), strict=True)
    return layer.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def measurements(eye, qs):
    """Read binary geometry and the three visible colour channels including alpha."""
    if eye.training or not 1 <= len(qs) <= 32:
        raise ValueError("Use a fixed camera with one through 32 sources")
    cells, index, sizes = table(qs)
    representations = [torch.zeros(1, 384)]
    for start in range(0, len(cells), 1024):
        views = np.asarray([glyph_views(g) for g in cells[start : start + 1024]])
        big = embed(eye, views[:, 1].copy())
        pooled = torch.from_numpy(coarse(views[:, 0])).reshape(len(views), -1).float() / 255
        representations.append(torch.cat((big, pooled), 1).half().float())
    n = max(len(a) + len(b) for a, b in qs)
    keys = np.zeros((len(qs), n), np.int32)
    layout = np.zeros((*keys.shape, SIDE), np.uint8)
    first = 0
    for i, (q, p) in enumerate(qs):
        m = len(q) + len(p)
        ids = index[first : first + m]
        keys[i, :m] = ids
        layout[i, :m] = positions(ids, len(q))
        first += m
    device = next(eye.parameters()).device
    return Input(
        Page(
            torch.as_tensor(keys, device=device),
            torch.as_tensor(layout, device=device),
            None,
            torch.tensor(sizes, device=device).view(-1, 2),
        ),
        torch.cat(representations).to(device),
    )


def ink_output(source, raw):
    location, prob, other = raw
    left, offset = divmod(location, INTERVAL)
    bits = Edges(left, offset + 1).pack()
    edge, errors = Edges.receive(bits)
    if any(errors):
        raise RuntimeError("Edge protection failure")
    return Raw(edge.subset(source).strip_labels(), bits, left, prob, other)


class Reader:
    def __init__(self, layer, eye, joint=None):
        self.layer = layer
        self.eye = eye
        self.arm = layer.arm
        self.joint = joint
        if (
            layer.training
            or eye.training
            or next(layer.parameters()).device != next(eye.parameters()).device
        ):
            raise ValueError("Use one device and frozen weights")

    @classmethod
    def load(cls, arm, pin, *, root=ROOT, device="cpu", file=None, joint=None):
        return cls(restore(arm, pin, root, device, file), camera(root, device), joint)

    def receive(self, value, camera=None):
        if self.joint is None and isinstance(value, (bytes, str)):
            raise ValueError("Provide the glyph stream or attach a text and .eqg converter")
        return WithTransport.receive(self, value, camera)

    @torch.inference_mode()
    def observe(self, pairs):
        return measurements(self.eye, pairs)

    @torch.inference_mode()
    def choose(self, sources, observation, *, raw=False, record=None):
        """With raw=True neither request nor answer needs an encoding."""
        if observation.page.sizes.tolist() != [[len(q), len(p)] for q, p in sources]:
            raise ValueError("Unaligned input lengths")
        logits = self.layer(observation.page, observation.bank)
        if record is not None:
            record(observation, logits)
        out = []
        for (_, source), route in zip(sources, decisions(logits, observation.page), strict=True):
            selected = ink_output(source, route)
            if raw or self.joint is None:
                out.append(selected)
            else:
                tagged = output(self.joint, source, *route, self.arm)
                if (
                    tagged.edges != selected.edges
                    or tagged.visual.fingerprint != selected.visual.fingerprint
                ):
                    raise RuntimeError("Output encoding changed the selected glyphs")
                out.append(tagged)
        return out

    def predict(self, pairs, *, raw=False, record=None):
        return self.choose(pairs, self.observe(pairs), raw=raw, record=record)

    def select(self, question, document, *, camera=None, raw=False, record=None):
        pair = (self.receive(question, camera), self.receive(document, camera))
        return self.predict([pair], raw=raw, record=record)[0]
