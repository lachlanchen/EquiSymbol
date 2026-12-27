"""Receipts shared by the whole-page visual reading comparison."""

from pathlib import Path
from research.reading_on import origin
from . import atlas as a, study as z
from .study import s, c, parent


RULE = "cbf9a056c6875e2c6020469637e3f961112522a5182cb15073ab79c45af0e03c"
DECISION = "89620a79791947410492524134661b6d13c138d8ab4da5f83a48d887f2cc377f"
METHODS = ("field", "predict")
VIEWS = ("normal", "other_q", "other_p")
DECODERS = ("grid", "continuous", "mean", "threshold")
WARM = "transfer"
BOARD = [
    Path("research/train_stream_corpus.py"),
    Path("research/named_drawings/study.py"),
]


def start(key, *parts, gpu=False):
    reg = c.check(z.A / "reading.md", RULE)
    terms = c.check(c.BASE / "visual-overlap/protocol.md", DECISION)
    return a.start(
        key,
        reg,
        terms,
        z.R / "pathways.py",
        z.R / "correspond.py",
        parent.R / "origin.py",
        z.S / "retina.py",
        z.S / "observe.py",
        z.S / "overlap.py",
        *parts,
        *(BOARD if gpu else []),
        gpu=gpu,
    )


def shapes():
    table, _ = a.names()
    buckets = {}
    for ch, col in table.items():
        try:
            tile = origin.bitmap(ch)
        except ValueError:
            continue
        if any(tile):
            buckets[tile] = min(buckets.get(tile, col), col)
    return buckets


def training():
    return [
        z.R / "fit.py",
        z.R / "calibrate.py",
        z.R / "patches.py",
        z.path("centres"),
        z.path("fovea"),
        z.path("patches"),
        z.path("calibration"),
        origin.FONT,
    ]


def primary():
    return [
        z.S / "reader.py",
        z.R / "learner.py",
        s.S / "context.py",
        s.S / "interval.py",
        z.path("streams"),
        parent.u.path("transfer"),
        parent.u.R / "study.py",
        parent.w.R / "study.py",
        parent.b.R / "study.py",
        s.file("scan"),
    ]


def scanner(pin, device="cuda"):
    from equisymbol.document_eye import observe as v
    from . import fit
    import torch

    data = z.read("calibration", pin)
    cen = z.read("centres", data["centres"])
    foc = z.read("fovea", data["fovea"])
    assert data["sample"] == cen["sample"] == foc["sample"]
    centres = fit.restore("centres", cen, device)
    fovea = fit.restore("fovea", foc, device)
    centres.to(memory_format=torch.channels_last)
    fovea.trunk.to(memory_format=torch.channels_last)
    return v.Camera(
        centres, fovea, data["calibrated"]["threshold"], data["detected"]["temperature"]
    ), data


def order(k, n):
    """Normal, same picture and donor question, donor picture and same question."""
    return dict(normal=(k, k), other_q=(k, (k + 1) % n), other_p=((k + 1) % n, k))


def id_of(arm, mode, rule):
    if arm == WARM and mode == "normal" and rule == "prior":
        return WARM
    assert arm in METHODS and mode in VIEWS and rule in DECODERS
    assert mode == "normal" or rule == "grid"
    return "/".join([arm, mode, rule])


def conditions():
    yield WARM, "normal", "prior"
    for key in METHODS:
        for mode in VIEWS:
            for rule in DECODERS if mode == "normal" else ("grid",):
                yield key, mode, rule
