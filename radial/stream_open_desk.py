"""Optical character hypotheses, lossless camera crops and a separate reading.

The editor is indexed by observed slots before joining lines. Layout changes
are therefore safe even if the user imports the matrix for a second edit.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
from math import exp

from PIL import Image
import torch
from torch.nn.utils.rnn import pad_sequence

from . import stream_open_print as optical
from .stream_folio import Folio, png
from .stream_intermediate import data_matrix, open_observations, replace_row, save_observations
from .stream_scalar import LENGTH, RADIX, Reading, modes
from .stream_scalar_layout import interpret

# Visible only when the independent decision and the inference assets are present.
DECISION = "80f93655363ee205f1fc55848362b8fbf7a03ff338bfb81532f111345991cf6c"
BIND = sha256(("scalar/1:" + optical.WEIGHTS + ":" + str(RADIX)).encode()).hexdigest()


def available():
    if not DECISION:
        return {}
    base = optical.BASE
    network = base / optical.DIRECTORY
    decision = base / optical.PUBLIC.parent / "open-print/verification.json"
    if not decision.is_file() or not (network / "reader.safetensors").is_file():
        return {}
    verdict = optical.record(decision, DECISION)["choices"]
    if not verdict["scalar"]:
        return {}
    art = verdict["regions"] and (network / "regions.safetensors").is_file()
    return dict(
        scalar=True,
        illustrated=art,
        union=art and verdict["union"],
        fit=optical.FIT,
        readout=optical.WEIGHTS,
        radix=RADIX,
        evidence=DECISION,
    )


def reproject(lens, original, features):
    """Repeat the readout from a tensor, preserving the original chunking."""
    pieces = data_matrix(features, len(original)).split(LENGTH)
    digits, logp = [], []
    for j in range(0, len(pieces), 16):
        part = pieces[j : j + 16]
        x = pad_sequence(part, batch_first=True).to(lens.device)
        lengths = torch.tensor([len(v) for v in part], device=lens.device)
        valid = torch.arange(x.shape[1], device=lens.device) < lengths[:, None]
        d, p = modes(lens.net(x, valid))
        if not p.isfinite().all():
            raise ArithmeticError("Invalid revised score")
        for row, indexes, scores in zip(part, d.tolist(), p.tolist(), strict=True):
            digits.extend(tuple(cell) for cell in indexes[: len(row)])
            logp.extend(scores[: len(row)])
    return Reading(original, tuple(digits), tuple(logp))


def witnessed(obs):
    """Number the original cells without forcing an inserted picture to have an ID."""
    raw = obs.capture.folio
    overlay = obs.combined
    if overlay is None:
        return raw, tuple(range(len(raw))), obs.bounds
    cells = tuple(
        pic if k is None else raw.cells[k]
        for k, pic in zip(overlay.origins, overlay.surface.cells, strict=True)
    )
    return Folio(cells), overlay.origins, overlay.boxes


def revise(obs, lens, positions, base, supplied):
    raw = obs.capture.folio
    direct, displayed = base
    changed = (displayed != supplied).any(dim=1).nonzero().flatten().tolist()
    if not changed:
        return obs, changed
    indexes = [positions[i] for i in changed]
    if None in indexes:
        raise ValueError("Keep an inserted image intact or use it as the donor for an optical slot")
    tensor = direct.clone()
    tensor[indexes] = supplied[changed]
    return replace(obs, estimates=reproject(lens, raw, tensor)), changed


def address(obs, ids, threshold):
    """Join lines in the camera sequence and remap the decision through inserted pictures."""
    result = obs.view(confidence=threshold, regions=obs.combined is not None)
    report = interpret(obs.reader.layout, obs.estimates, confidence=threshold)
    kept = set(report.mapping.positions)
    positions = [i for i, k in enumerate(ids) if k is None or k in kept]
    if tuple(ids[i] for i in positions) != result.origins:
        raise ArithmeticError("Unaligned page positions")
    lookup = {k: i for i, k in enumerate(ids) if k is not None}
    signals = [dict(asdict(b), at=lookup[b.at]) for b in report.plan.breaks if b.at in lookup]
    return result, positions, signals


def setup(reader, illustrations):
    from .read_lines import Reader

    if reader.open_page is None:
        layer = optical.restore(shared=reader.bridge.reader.camera)
        reader.open_page = optical.OpenPrint(Reader.load("print"), layer)
    base = reader.open_page
    if not illustrations:
        return optical.OpenPrint(base.reader, base.lens)
    if base.regions is None:
        base.regions = optical.detector()
    return base


@torch.inference_mode()
def read(desk, body, reader):
    from .stream_desk import b64, bounded, decode, mark
    from .stream_reading_desk import capture, marked, marked_file
    from .stream_ink_sheet import sheet, InvalidPage

    policy = body["read"]
    if policy not in ("scalar", "illustrated") or not (reader.open_modes or {}).get(policy):
        raise ValueError("This reading model is unavailable")
    value = body["input"]
    if not isinstance(value, dict) or set(value) != {"image"}:
        raise ValueError("Give the camera a page image")
    model = setup(reader, policy == "illustrated")
    obs = model.observe(mark(desk.agent, value))
    raw = bounded(obs.capture.folio)
    witness, ids, boxes = witnessed(obs)
    bounded(witness)
    if not 0 < len(witness) <= 4096 or len(raw) > 4096:
        raise ValueError("Use up to 4,096 visual slots")
    eye = reader.bridge.reader
    # Match the original camera batch, even if a second pass has found pictures.
    (direct,) = eye.observe([raw.strip_labels()])
    if obs.combined is not None:
        (displayed,) = eye.observe([witness.strip_labels()])
        for i, k in enumerate(ids):
            if k is not None:
                displayed[i] = direct[k]
    else:
        displayed = direct
    actual = data_matrix(displayed, len(witness))
    values = (
        open_observations(witness, BIND, decode(body["observation"]))
        if "observation" in body
        else actual
    )
    if "substitute" in body:
        sub = body["substitute"]
        if not isinstance(sub, dict) or set(sub) != {"at", "from"}:
            raise ValueError("Supply one source and destination")
        src = sub["from"]
        if isinstance(src, int) and not isinstance(src, bool):
            if not 0 <= src < len(witness):
                raise ValueError("Missing source position")
            row = values[src : src + 1]
        else:
            donor = capture(desk, src)
            if len(donor) != 1:
                raise ValueError("One donor image required")
            (row,) = eye.observe([donor])
        values = replace_row(values, sub["at"], row)
    obs, changed = revise(obs, model.lens, ids, (direct, actual), values)
    threshold = body.get(
        "threshold", 0.9 if policy == "illustrated" and reader.open_modes["union"] else 0.0
    )
    surface, positions, signals = address(obs, ids, threshold)
    if witness.take(positions).fingerprint != surface.visual.fingerprint:
        raise ArithmeticError("Layout did not preserve the original glyphs")
    joint = reader.bridge.joint
    used = surface.named(joint)
    data = save_observations(witness, BIND, values)
    show = marked(desk, witness)
    estimates = obs.estimates
    text = estimates.text
    for rec, box in zip(show["items"], boxes, strict=True):
        rec["box"] = box
    assigned = [None] * len(witness)
    for i, c in zip(positions, surface.letters, strict=True):
        assigned[i] = c
    preview = obs.photo.copy()
    preview.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    orientation = obs.capture.view
    inserted = [i for i, k in enumerate(ids) if k is None]
    retained = set(positions)
    layout = dict(
        method="learned",
        characters=list(surface.letters),
        positions=positions,
        image_only=[i for i in positions if assigned[i] is None],
        text=surface.projected,
        original=witness.fingerprint,
        signals=signals,
        omitted=[i for i in range(len(witness)) if i not in retained],
        camera_indices=list(ids),
        camera=raw.fingerprint,
        inserted=inserted,
        sensor=policy,
        weights=optical.LAYOUT,
        eqg=marked_file(joint, used),
    )
    if policy == "illustrated":
        layout["regions"] = optical.VOTES
    raw_export = None
    if raw.fingerprint != witness.fingerprint:
        try:
            raw_html = b64(sheet(raw))
        except InvalidPage:
            raw_html = None
        raw_export = dict(eqg=marked_file(joint, raw), html=raw_html)
    info = dict(
        policy=policy,
        threshold=threshold,
        reader="scalar",
        fit=optical.FIT,
        digits=len(RADIX),
        exact=[None] * len(witness),
        assigned=assigned,
        changed=changed,
        candidate="".join(text[k] if k is not None else "\ufffc" for k in ids),
        probability=[exp(estimates.logp[k]) if k is not None else None for k in ids],
        code=b64(
            bytes(
                v for k in ids for v in (estimates.digits[k] if k is not None else (255,) * len(RADIX))
            )
        ),
        alphabet=BIND,
        observation=b64(data),
        matrix=sha256(data).hexdigest(),
        capture=show,
        raw=raw_export,
        used=used.fingerprint,
        layout=layout,
        plane=dict(
            size=obs.photo.size,
            preview=b64(png(preview)),
            turns=int(orientation.orientation.turns),
            deskew=float(orientation.deskew),
            space="upright",
        ),
    )
    return info, witness, used
