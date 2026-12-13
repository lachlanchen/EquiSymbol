"""Keep the physical surface, an editable matrix, and its optional reading separate.

A source can always be saved as a picture, even when no text decoder applies.
Explicit interventions change the interpretation, never the witness.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from struct import Struct
from types import SimpleNamespace

import numpy as np
import torch

from .stream_codec import START, USER, ASSISTANT, END
from .stream_decoding import Decoder
from .stream_exchange import dumps, loads
from .stream_folio import Folio
from .stream_optical_words import Readings
from .stream_visible_decode import Pen
from .stream_visible_law import Index

ROWS = 4096
WIDTH = 384
MAGIC = b"EQR\x01"
HEADER = Struct("<4sII32s32s")
FLOAT = np.dtype("<f4")


def data_matrix(x, length):
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape != (length, WIDTH):
        raise ValueError("Expected one 384-value observation per rectangle")
    if not x.is_floating_point() or not 1 <= length <= ROWS:
        raise ValueError("Invalid image feature count or dtype")
    x = x.detach().to("cpu", torch.float32).contiguous()
    if not x.isfinite().all() or x.abs().max() > 32:
        raise ValueError("Nonfinite or out-of-range observation")
    return x


def save_observations(surface, alphabet_digest, matrix):
    """Little-endian float32 with row order, source, and alphabet checks."""
    start = HEADER.pack(
        MAGIC, len(surface), WIDTH, bytes.fromhex(surface.fingerprint), bytes.fromhex(alphabet_digest)
    )
    payload = start + data_matrix(matrix, len(surface)).numpy().astype(FLOAT, copy=False).tobytes()
    return payload + sha256(payload).digest()


def open_observations(surface, alphabet_digest, raw):
    if (
        not isinstance(raw, bytes)
        or len(raw) != HEADER.size + len(surface) * WIDTH * 4 + 32
        or not 0 < len(surface) <= ROWS
    ):
        raise ValueError("Feature file size mismatch")
    if sha256(raw[:-32]).digest() != raw[-32:]:
        raise ValueError("Damaged observations")
    if HEADER.unpack_from(raw) != (
        MAGIC,
        len(surface),
        WIDTH,
        bytes.fromhex(surface.fingerprint),
        bytes.fromhex(alphabet_digest),
    ):
        raise ValueError("Observations belong to a different image, alphabet or layout")
    buf = np.frombuffer(raw, dtype=FLOAT, offset=HEADER.size, count=len(surface) * WIDTH).reshape(
        -1, WIDTH
    )
    return data_matrix(torch.from_numpy(buf.astype(np.float32, copy=True)), len(surface))


def replace_row(values, index, donor):
    """Copy another observation without changing the source photograph."""
    observed = data_matrix(values, len(values))
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(observed):
        raise ValueError("Missing feature row")
    row = data_matrix(donor, 1)
    result = observed.clone()
    result[index].copy_(row[0])
    return result


@dataclass(frozen=True)
class Interpretation:
    eyes: Readings
    exact: tuple[str | None, ...]
    features: torch.Tensor
    changed: tuple[int, ...]

    def decide(self, policy="suggest", threshold=0.95):
        # A model score is not a certificate that the glyph has a code point.
        # An undecided cell keeps its original pixels in the model input.
        if policy not in ("exact", "suggest", "forced", "optical"):
            raise ValueError("Unknown reading rule")
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError("Invalid reading threshold")
        reads = self.eyes
        overrides = set(self.changed)
        output = []
        for i, code in enumerate(self.exact):
            if policy != "optical" and code is not None and (i not in overrides or policy == "exact"):
                output.append(code)
            elif policy == "exact" or (policy == "suggest" and reads.probability[i] < threshold):
                output.append(None)
            else:
                output.append(reads.letters[i])
        return tuple(output)

    def materialize(self, joint, policy="suggest", threshold=0.95):
        """Language-facing view only. The original rectangles stay in eyes.original."""
        alphabet = joint.alphabet.spelling
        proposal = self.decide(policy, threshold)
        cells = []
        for original, c in zip(self.eyes.original.cells, proposal, strict=True):
            if c is None:
                cells.append(original.anonymous())
            else:
                g = alphabet.cell(c)
                if joint.known(g) != c:
                    raise ValueError("Unrecoverable spelling")
                cells.append(g)
        surface = Folio(tuple(cells))
        return joint.read(joint.encode(surface)).cells


class Bridge:
    def __init__(self, joint, layer, outlines=None):
        self.joint = joint
        self.reader = layer
        self.outlines = outlines

    def capture(self, cells):
        if not isinstance(cells, Folio) or not 0 < len(cells) <= ROWS:
            raise ValueError("Use one non-empty stream of up to 4,096 glyphs")
        # Resolve canonical ink only after stripping every caller-supplied label.
        wire = dumps(self.joint.encode(cells.strip_labels()))
        clean = self.joint.read(loads(wire, self.joint)).cells
        if clean.strip_labels() != cells.strip_labels():
            raise ArithmeticError("Capture changed the input")
        return clean

    @torch.inference_mode()
    def interpret(self, source, matrix=None):
        original = self.capture(source)
        (actual,) = self.reader.observe([original])
        actual = data_matrix(actual, len(original))
        if matrix is None:
            injected = actual
        elif isinstance(matrix, bytes):
            injected = open_observations(original, self.reader.digest, matrix)
        else:
            injected = data_matrix(matrix, len(original))
        changed = tuple((actual != injected).any(dim=1).nonzero().flatten().tolist())
        (r,) = self.reader.project([original], [injected])
        exact = []
        for c in original.cells:
            letter = self.joint.known(c)
            if letter is None and self.outlines is not None:
                options = self.outlines.matches(c)
                if len(options) == 1:
                    letter = options[0]
            exact.append(letter)
        return Interpretation(r, tuple(exact), injected.clone(), changed)


@dataclass(frozen=True)
class Generated:
    prompt: int
    dropped: int
    ids: tuple[int, ...]
    stops: str
    before: Folio
    visual: Folio
    text: str
    ends: tuple[tuple[int, str], ...]


class NativePen:
    """A normal assistant turn. Only a sequence of emitted marks can feed back a word."""

    def __init__(self, joint, model, codec):
        if tuple(codec.vocabulary) != tuple(joint.alphabet.words):
            raise ValueError("Incompatible native dictionary")
        self.decoder = Decoder(model, codec, compact=True)
        self.index = Index(joint, (END,))
        self.joint = joint

    @torch.inference_mode()
    def generate(self, stream, limit=128, *, policy="path", listen=None):
        read = self.joint.read(self.joint.encode(stream)).cells
        if any(g.text is None for g in read.cells):
            raise ValueError("An unspelled rectangle requires the mixed writer")
        dec = self.decoder
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 512:
            raise ValueError("Output budget must be between 1 and 512")
        ids = list(dec.codec.encode(read.project()))
        room = dec.model.cfg.context - limit - 4
        if room < 1 or not ids:
            raise ValueError("Missing prompt or insufficient model context")
        clipped = max(0, len(ids) - room)
        query = [START, USER, *ids[clipped:], END, ASSISTANT]
        # Recertify the input addresses. No caption travels with this round trip.
        checked, packed = self.joint.code.pass_through(query)
        if tuple(checked) != tuple(query) or self.joint.code.recover(packed).ids != tuple(query):
            raise ArithmeticError("Changed prompt")
        current = torch.tensor([checked], device=dec.device, dtype=torch.long)
        pen = Pen(self.index.book(), policy, output=listen)
        cache = {}
        state = 0
        for i in range(limit):
            h = dec.hidden(current, cache)
            logits = dec.readout(h[:, -1]).float()
            legal = dec.wire.legal(state, limit - i, pen.feedback, False, None)
            logits = logits.masked_fill(~legal, -torch.inf)[:, : END + 1]
            # The feedback ID is recovered only after listen() observes ink.
            current, _ = pen.choose(SimpleNamespace(logits=logits, gate=None))
            k = pen.feedback[-1]
            if k == END:
                break
            state = dec.wire.table[state][k]
            current = current[:, None]
        if state:
            raise ArithmeticError("Byte sequence ended prematurely")
        visual = pen.book.render(pen.ink)
        raw = Folio(tuple(c for v in pen.ink for c in v.surface.cells))
        text = self.joint.alphabet.spelling.bytes(visual).decode()
        emitted = tuple(k for k in pen.feedback if k != END)
        if dec.codec.decode(emitted) != text:
            raise ArithmeticError("Returned glyphs disagree with feedback")
        if self.joint.read(self.joint.encode(visual)).cells.fingerprint != visual.fingerprint:
            raise ArithmeticError("Symbol round trip changed a visual answer")
        return Generated(
            len(query),
            clipped,
            tuple(pen.feedback),
            "eos" if pen.feedback[-1] == END else "cap",
            raw,
            visual,
            text,
            tuple((len(v.surface), v.boundary) for v in pen.ink),
        )
