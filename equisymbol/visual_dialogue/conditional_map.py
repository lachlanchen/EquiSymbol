"""Locate writing in a photograph. No language model, recogniser or labelled alphabet.

The fixed parts of this computation take a PIL image and ordered glyph cells.
The callers choose whether to render those cells from text or send raw pictures.
"""

from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np
from PIL import Image
import torch
from . import conditional_ink as m


@dataclass(frozen=True)
class Scene:
    size: tuple
    view: tuple
    frame: np.ndarray
    ids: np.ndarray
    boxes: np.ndarray
    blank: np.ndarray
    visual: m.Page


def plane(pic):
    if pic.width * pic.height <= 32_000_000:
        return pic
    scale = math.sqrt(32_000_000 / (pic.width * pic.height))
    return pic.resize(
        tuple(max(1, math.floor(k * scale)) for k in pic.size), Image.Resampling.LANCZOS
    )


@torch.inference_mode()
def inspect(net, pic):
    if pic.mode != "RGB":
        raise ValueError("Supply an RGB photograph")
    reduced = plane(pic)
    tensors = m.photograph(reduced)
    grey, colour, paper = [
        torch.as_tensor(x, device=net.sites.device)[None] for x in tensors
    ]
    vision = net.page(grey, colour, paper)
    corners = m.fitting(vision.center, vision.span, paper)[0].cpu().numpy()
    places = np.flatnonzero(vision.valid[0].cpu().numpy())
    blank = vision.blank[0].cpu().numpy()[places]
    if len(places) < 2 or not np.isfinite(blank).all():
        raise ArithmeticError("Need finite ink over the eligible grid")
    boxes = m.enclose(corners[places], pic.size)
    return Scene(pic.size, reduced.size, tensors[-1], places, boxes, blank, vision)


@torch.inference_mode()
def observe(net, scene, cells, role):
    if role == "question":
        tile = m.cue(m.question(cells), m.QWIDTH)
    elif role == "answer":
        tile = m.cue(m.answer(cells), 1)
    else:
        raise ValueError("Unknown cue")
    pixels = torch.as_tensor(tile, device=net.sites.device)[None]
    cue = net.observe(scene.visual, pixels, role)
    delta = cue.delta[0].cpu().numpy()[scene.ids]
    if not np.isfinite(delta).all() or (not bool(cue.present[0]) and np.any(delta)):
        raise ArithmeticError("Invalid conditional field")
    return tile, delta


def scores(blank, ask, reply=None):
    u = blank.astype(np.float64)
    q = u + ask
    out = dict(blank=u, question=q)
    if reply is not None:
        y = u + reply
        out.update(answer=y, corrected=q + reply, doubled=q + y)
    return out


def gap(a):
    if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Expected a finite site distribution")
    i = int(a.argmax())
    rival = float(np.partition(a, -2)[-2])
    return i, Fraction(float(a[i])) - Fraction(rival)


def radius(ends):
    """Exact supremal common score perturbation on two saved binary endpoint fields."""
    if len(ends) != 2 or ends[0].shape != ends[1].shape:
        raise ValueError("Different site sets")
    (i, g), (j, h) = map(gap, ends)
    if i != j or min(g, h) == 0:
        return None
    best = min(g, h) / 2
    return dict(
        choice=i, numerator=str(best.numerator), denominator=str(best.denominator)
    )


def query(net, photo, question, answer=None):
    """First maxima on a common grid, with byte-preserving crops in the original frame."""
    field = inspect(net, photo)
    _, ask = observe(net, field, question, "question")
    reply = observe(net, field, answer, "answer")[1] if answer is not None else None
    laws = scores(field.blank, ask, reply)
    values = {}
    for k, v in laws.items():
        i, margin = gap(v)
        box = tuple(map(int, field.boxes[i]))
        values[k] = dict(
            box=box,
            pixels=photo.crop(box),
            site=int(field.ids[i]),
            choice=i,
            margin=float(margin),
        )
    bound = radius([laws["corrected"], laws["doubled"]]) if reply is not None else None
    return values, bound
