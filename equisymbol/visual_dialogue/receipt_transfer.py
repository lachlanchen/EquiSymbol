"""Allocate receipt fields from photographed marks and return both kinds of ink.

The transcribed alphabet may grow. Common logit shifts leave all
conditional odds within the original alphabet unchanged at initialization.
No store label or formatted number enters a forward call.
"""

from __future__ import annotations

from hashlib import sha256
import numpy as np
import torch
from torch import nn
from safetensors.torch import load as decode_state

from radial.stream_folio import Glyph, Folio
from equisymbol.visible_reply import Carrier
from . import amount_lens as m, receipts, transfer_amounts as prior

EXTRA = "RM$ "
ALPHABET = m.ALPHABET + EXTRA
SYSTEMS = ("first", "empty", "set")
PREFIX = -6.0
PAST = {
    "detector": "3cc11ed53727e667388e56b3eb03b931d6f4fa8eb143024dd3bbd1d4d3d00855",
    "pen": "6d17b0b49238e19708752730f3fe11926cf632a4e9dbc6c411cf4d9cfc5fbfd5",
    "assign": "7dced7994a8b1e6e86dc8c4cced3865c8e5ad84ed793c416e914885631c1ac9a",
}


def parent():
    return prior.sources(
        prior.ROOT, receipts.DEFAULT / "detector.safetensors", "outside"
    )


def checked(path, key):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != key:
        raise ValueError("Mismatched receipt component")
    return decode_state(raw)


def lift(weight, bias, codes, new):
    """Decode the old logits, append constants, re-encode at the new dimension."""
    a, n = codes.shape
    k = new.size(1)
    if (
        k <= n
        or a + 1 != n
        or weight.shape[0] != a
        or bias.shape != (a,)
        or new.shape != (k - 1, k)
    ):
        raise ValueError("Incompatible alphabets")
    old = codes.double()
    output = new.double()
    bridge = output[:, :n] @ old.T
    w = (bridge @ weight.double().flatten(1)).reshape(k - 1, *weight.shape[1:])
    b = bridge @ bias.double() + PREFIX * output[:, n:].sum(1)
    return w.to(weight), b.to(bias)


class Pen(m.Pen):
    def __init__(self):
        super().__init__()
        self.trace[-1] = nn.Conv1d(self.trace[-1].in_channels, len(ALPHABET), 1)
        self.code = m.simplex(len(ALPHABET) + 1)

    def inherit(self, state):
        if not torch.equal(state["code"], m.simplex(len(m.ALPHABET) + 1)):
            raise ValueError("Wrong prior code")
        prev = dict(state)
        a, b = "trace.2.weight", "trace.2.bias"
        prev[a], prev[b] = lift(prev[a], prev[b], prev["code"], self.code)
        prev["code"] = self.code
        self.load_state_dict(prev, strict=True)


def initialize(layer):
    code = "assign" if layer in SYSTEMS else layer
    module = {"assign": m.Allocation, "pen": Pen, "detector": m.Retina}[code]()
    state = checked(parent()[code], PAST[code])
    if code == "pen":
        module.inherit(state)
    else:
        module.load_state_dict(state, strict=True)
    return module


def symbols(path):
    if any(k < 0 or k > len(ALPHABET) for k in path):
        raise ValueError("Unknown event")
    return "".join(ALPHABET[k - 1] for k in receipts.collapse(path))


class Printer(receipts.Printer):
    def __init__(self):
        super().__init__()
        self.cells += (
            self.table.alphabet.spelling.render(EXTRA.encode()).strip_labels().cells
        )
        if len(self.cells) != 1 + len(ALPHABET):
            raise ValueError("Expected individual visible glyphs")

    def form(self, page, vector, joint=False):
        if joint or not np.isfinite(vector).all():
            raise ValueError("Expected finite independent scores")
        n = m.D * (m.SITES + 1)
        scores = vector[:n].reshape(m.D, m.SITES + 1)
        info = vector[n:].reshape(m.SITES, 44)
        boxes = receipts.locate(page.size, info[:, :4])
        tracks = info[:, 4:].astype(np.int64)
        if (
            not np.array_equal(tracks, info[:, 4:])
            or tracks.min() < 0
            or tracks.max() > len(ALPHABET)
        ):
            raise ValueError("Invalid pen logits")
        paths = tracks.tolist()
        files = {}
        fields = []
        for label, j in zip(m.NAMES, scores.argmax(-1).tolist(), strict=True):
            loc = answer = value = None
            events = receipts.collapse(paths[j - 1]) if j else [0]
            if events:
                wire = Carrier.make(
                    self.table, Folio(tuple(self.cells[u] for u in events))
                )
                if wire.corrections:
                    raise ValueError("Damaged spelling stream")
                value = "".join(wire.characters)
                if value != (symbols(paths[j - 1]) if j else "?"):
                    raise ValueError("Glyph readback disagrees")
                answer = label + ".eqg"
                files[answer] = wire.payload
            if j:
                a, b, r, z = boxes[j - 1]
                if a < r and b < z:
                    crop = Glyph.from_image(page.crop((a, b, r, z)))
                    loc = label + "-source.eqg"
                    files[loc] = Carrier.make(self.table, Folio((crop,))).payload
            fields.append(
                dict(
                    name=label,
                    site=j,
                    witness=loc,
                    answer=answer,
                    value=value,
                    status="absent"
                    if not j
                    else "complete"
                    if answer and loc
                    else "incomplete",
                )
            )
        return receipts.Form(fields, boxes, paths, scores.tolist(), files)


class Reader(prior.Reader):
    @classmethod
    def load(cls, folder, *, device="cpu", mode="set", expected):
        if mode not in SYSTEMS:
            raise ValueError("Unsupported partial reader")
        net = receipts.Machine()
        net.pen = Pen()
        weights = {}
        for part, layer in [
            ("detector", net.detector),
            ("pen", net.pen),
            (mode, net.allocate),
        ]:
            name = part + ".safetensors"
            layer.load_state_dict(checked(folder / name, expected[name]), strict=True)
            weights[name] = expected[name]
        if not torch.equal(net.pen.code, m.simplex(len(ALPHABET) + 1)):
            raise ValueError("Wrong code")
        dev = torch.device(device)
        net.eval().to(device=dev, memory_format=torch.channels_last).requires_grad_(
            False
        )
        return cls(
            receipts.Compiled(net, dev),
            Printer(),
            mode,
            sum(p.numel() for p in net.parameters()),
            weights,
        )
