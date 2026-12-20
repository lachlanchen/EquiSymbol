"""Require negative visual evidence before replacing a generated headword.

Reading the same printed word is useful only if its appearance agrees with
the actual pixels. This test says nothing about whether that word is the
subject of the question, nor whether the referenced page contains an answer.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image, ImageChops
from . import ink, shape_names as names


@dataclass(frozen=True)
class Evidence:
    route: str
    checked: bool = False
    score: float | None = None
    face: int | None = None
    degrees: int | None = None
    origin: tuple | None = None


def template(name, serif):
    try:
        im = ink.compose(ink.typeset(name, serif=serif))
    except ValueError:
        return None
    mask = ImageChops.invert(im.convert("L"))
    box = mask.getbbox()
    if box is None:
        return None
    data = np.asarray(mask.crop(box))
    return data if data.max() > data.min() else None


def evidence(picture, word):
    if not isinstance(word, str) or not word.isprintable() or not word.strip():
        return None
    view = names.grey(picture)
    best = None
    for face in (0, 1):
        tile = template(word, bool(face))
        if tile is None:
            continue
        for angle in (0, -1, 1):
            im = (
                view.rotate(
                    angle, Image.Resampling.BILINEAR, expand=True, fillcolor=255
                )
                if angle
                else view
            )
            if tile.shape[1] > im.width or tile.shape[0] > im.height:
                continue
            response = cv2.matchTemplate(
                255 - np.asarray(im), tile, cv2.TM_CCOEFF_NORMED
            )
            _, score, _, xy = cv2.minMaxLoc(response)
            if np.isfinite(score) and (best is None or best[0] < score):
                best = (score, face, angle, xy)
    return best


def choose(picture, ordinary, complete, candidate):
    """Inputs are only the question and the two proposed readings."""
    if candidate is None or (complete and candidate == ordinary):
        return Evidence("generated")
    match = evidence(picture, ordinary) if complete else None
    if match is None:
        return Evidence("point", True)
    return Evidence(
        "generated" if match[0] >= names.MIN_SCORE else "point", True, *match
    )
