"""A provisional read may guide the pointer. Only the original page supplies the answer.

A second map supplies observed pixels for the same number of text features.
The two maps cannot silently change the number or order of glyphs.
"""

from __future__ import annotations
import numpy as np
import torch
from .stream_actions import Unmapped
from .stream_folio import Folio
from .stream_selection_input import Palette, as_query, INTERVAL
from .stream_visual_selection import pack, backbone_features
from .stream_visual_answer import output

VIEWS = ("original", "reading", "dual")


def provisional(joint, folio):
    """Map one predicted scalar per location, or leave the rectangle alone."""
    parts = []
    for g in folio.cells:
        form = g
        c = g.suggested
        if (
            joint.known(g) is None
            and g.box is not None
            and g.method in ("ink", "midpoint")
            and isinstance(c, str)
            and len(c) == 1
            and not 0xD800 <= ord(c) <= 0xDFFF
        ):
            try:
                candidate = joint.alphabet.spelling.cell(c)
            except (Unmapped, KeyError, ValueError):
                candidate = None
            if candidate is not None and joint.known(candidate) == c:
                form = candidate
        parts.append(form)
    return Folio(tuple(parts))


def signals(joint, align, question, page, view, device):
    if view not in VIEWS:
        raise ValueError("Unknown evidence")
    index = Palette(joint)
    q = index.encode(question)
    orig = index.encode(page)
    shadow = page if view == "original" else provisional(joint, page)
    letters = orig if view == "original" else index.encode(shadow)
    assert len(letters) == len(orig)
    x = as_query(align, index, q, letters)
    batch = pack([x]).to(device)
    render = None
    if view == "dual":
        observed = np.zeros(batch.view.shape[1], dtype=np.int32)
        observed[: len(q) + len(orig)] = q + orig
        render = torch.from_numpy(observed[None]).to(device)
    return batch, torch.from_numpy(index.table()).to(device), render


@torch.inference_mode()
def answer(reader, question, cuts, view="dual", *, pool=False):
    """Pass the camera's Folio, preserving its boxes and tentative readings."""
    core = reader.core
    if reader.arm != "joint":
        raise ValueError("Requires the joint layer")
    batch, palette, hints = signals(reader.joint, reader.align, question, cuts, view, core.device)
    features = backbone_features(core.net, core.table, batch)
    logits = core.layer(batch, palette, features, ink_indices=hints)
    if not torch.isfinite(logits.amax()):
        raise ArithmeticError("Missing page prediction")
    prob = logits.softmax(1)
    a, b = prob[0].topk(2).values.tolist()
    choice = int(logits.argmax()) - len(question) * INTERVAL
    record = None
    if pool:
        from .stream_interval_mass import decode, UNIT

        values = prob.reshape(-1, INTERVAL)[len(question) : len(question) + len(cuts)].cpu().numpy()
        total = decode(cuts.cells, values, choice)
        record = total.receipt()
        choice = total.index
        a, b = total.mass / UNIT, None
    return output(
        reader.joint, cuts, choice, a, b, "paper-" + view + ("-pooled" if pool else "")
    ), record


def photograph(camera, image):
    """One raw stream from a whole picture without edition hints, crops or historical routing."""
    from .stream_capture import cut
    from .stream_vision import image_from

    source = image_from(image)
    with camera.guard:
        view = camera.model.camera.reader(source)
        seen = cut(source, view, camera.model.tiles)
        seen.verify()
    return seen
