"""Optional contextual readings of a physical stream, without a training dependency."""

from __future__ import annotations
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import json
from typing import Iterable

import numpy as np
from safetensors.torch import load_file
import torch

from .stream_folio import Folio
from .stream_reading_layer import CENTRAL, LENGTH, MEASURE, NAMES, Layer, FIELD
from .stream_reading_pixels import glyph_views, coarse
from .stream_shelf import file_hash
from .stream_typebank import Matcher, embed

BASE = Path(__file__).resolve().parents[1]
PUBLIC = Path("evidence/stream-v1/reading-layer")
PRIVATE = Path(".local/stream-v1/reading-layer")
EYE = Path("ancient/manuscripts/reading/adaptation")
ROWS = 34840
COEFFICIENTS = ((1, 0), (0, 1), (1, 1), (1, 2))


def checked(file, pin):
    if not pin or len(pin) != 64 or file_hash(file) != pin:
        raise ValueError("Optical reading asset changed")
    return file


def record(file, pin):
    return json.loads(checked(file, pin).read_bytes())


def encode(address):
    if isinstance(address, bool) or not isinstance(address, int) or not 0 <= address < ROWS:
        raise ValueError("Invalid optical label")
    a, b = divmod(address, FIELD)
    return bytes((a, b, (a + b) % FIELD, (a + 2 * b) % FIELD))


def recover(slots: Iterable[int | None]):
    """Recover up to two *known* erasures. Check every remaining coordinate."""
    slots = tuple(slots)
    if len(slots) != 4 or any(
        v is not None and (isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < FIELD)
        for v in slots
    ):
        raise ValueError("Four field coordinates required")
    where = [i for i, v in enumerate(slots) if v is not None]
    if len(where) < 2:
        raise ValueError("At least two good coordinates required")
    i, j = where[:2]
    u, v = COEFFICIENTS[i]
    w, z = COEFFICIENTS[j]
    d = pow(u * z - v * w, -1, FIELD)
    a = (z * slots[i] - v * slots[j]) * d % FIELD
    b = (u * slots[j] - w * slots[i]) * d % FIELD
    address = a * FIELD + b
    word = encode(address)
    if any(word[k] != slots[k] for k in where):
        raise ValueError("Contradictory address")
    return address


@dataclass(frozen=True)
class Readings:
    # This interpretation can be discarded without losing the images.
    original: Folio
    alphabet: str
    letters: str
    data: bytes
    probability: tuple[float, ...]
    rival: tuple[float, ...]

    def __post_init__(self):
        n = len(self.original)
        if (
            not isinstance(self.data, bytes)
            or len(self.data) != 4 * n
            or len(self.letters) != n
            or len(self.rival) != n
            or len(self.probability) != n
            or any(not 0 <= b <= a <= 1 for a, b in zip(self.probability, self.rival, strict=True))
        ):
            raise ValueError("Malformed reading")

    def annotated(self, *, threshold):
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid minimum probability")
        # Remove any other text claims, and never make a hypothesis a known scalar.
        return Folio(
            tuple(
                replace(
                    cell,
                    text=None,
                    suggested=c if p >= threshold else None,
                    confidence=p,
                    method="contextual",
                )
                for cell, c, p in zip(self.original.cells, self.letters, self.probability, strict=True)
            )
        )


class OpticalReader:
    def __init__(self, camera, bank, alphabet, layer=None):
        if (
            len(alphabet) != ROWS
            or len(set(alphabet)) != ROWS
            or bank.shape != (ROWS, CENTRAL)
            or not bank.isfinite().all()
            or not torch.allclose(bank.norm(dim=1), torch.ones_like(bank[:, 0]), atol=0.002)
            or camera.training
            or (layer is not None and layer.training)
        ):
            raise ValueError("Invalid frozen reader")
        self.camera = camera
        self.layer = layer
        self.bank = bank.detach()
        self.device = self.bank.device
        self.alphabet = alphabet
        self.digest = sha256(alphabet.encode()).hexdigest()
        self.label = "reference" if layer is None else layer.mode

    @classmethod
    def load(cls, pin, mode="selected", *, device="cpu", root=BASE):
        root = Path(root).resolve()
        public = root / PUBLIC
        release = record(public / "choice.json", pin)
        if mode == "selected":
            mode = release["decision"]["preference"]
        if mode not in NAMES:
            raise ValueError("Invalid reading layer")
        folder = root / PRIVATE
        features = record(public / "features.json", release["observations"])
        plates = record(public / "paint.json", features["plates"])
        labels = record(public / "sources.json", plates["data"])
        names = checked(folder / "sources/alphabet.txt", labels["files"]["alphabet.txt"]).read_text(
            encoding="utf8"
        )
        eye = record(root / "evidence/stream-v1" / EYE / "fit.json", features["eye"])
        backbone = Matcher.restore(
            root / ".local/stream-v1" / EYE / "reader.safetensors", eye["weights"]
        ).net
        bank = "reference.safetensors"
        f = checked(folder / "observations" / bank, features["files"][bank])
        keys = load_file(str(f))["keys"].float().to(device)
        net = None
        if mode != "reference":
            properties = record(public / (mode + "-fit.json"), release["fits"][mode])
            if properties["observations"] != release["observations"] or properties["mode"] != mode:
                raise ValueError("Mismatched camera")
            f = checked(folder / (mode + ".safetensors"), properties["weights"])
            net = Layer(len(names), mode)
            net.load_state_dict(load_file(str(f)), strict=True)
            net = net.eval().requires_grad_(False).to(device)
        return cls(backbone.eval().requires_grad_(False).to(device), keys, names, net)

    def translate(self, original, words, probabilities, rivals):
        if not isinstance(words, bytes) or len(words) != 4 * len(original):
            raise ValueError("Exactly four bytes per reading")
        letters = "".join(self.alphabet[recover(words[i : i + 4])] for i in range(0, len(words), 4))
        return Readings(original, self.digest, letters, words, tuple(probabilities), tuple(rivals))

    @torch.inference_mode()
    def observe(self, source):
        """Return the intermediate tensor before characters are considered.

        Each row is one observed image. Neither labels nor recognizer proposals
        enter the input. Identical pixels share only the computation of their
        physical features. Later layers see each occurrence in place.
        """
        source = list(source)
        cache = {}
        offsets = []
        unique = []
        for sheet in source:
            if not isinstance(sheet, Folio):
                raise ValueError("Visual observations require a Folio")
            out = []
            for cell in sheet.cells:
                key = cell.width, cell.height, cell.rgba
                idx = cache.get(key)
                if idx is None:
                    idx = len(cache)
                    cache[key] = idx
                    unique.append(cell)
                out.append(idx)
            offsets.append(out)
        index = []
        for start in range(0, len(unique), 1024):
            raw = np.asarray([glyph_views(v) for v in unique[start : start + 1024]])
            center = embed(self.camera, raw[:, 1].copy())
            small = torch.from_numpy(coarse(raw[:, 0])).reshape(len(raw), -1).float() / 255
            index.append(torch.cat((center, small), 1).half().float())
        bank = torch.cat(index, dim=0) if index else torch.empty(0, 384)
        return [bank.index_select(0, torch.tensor(row, dtype=torch.long)) for row in offsets]

    @torch.inference_mode()
    def project(self, original, measurements, *, max_positions=1536):
        """Inject one feature vector per position without changing its source image."""
        original = list(original)
        if not LENGTH <= max_positions <= 3072 or len(original) != len(measurements):
            raise ValueError("Invalid batch")
        parts = []
        out = []
        for i, (sheet, data) in enumerate(zip(original, measurements, strict=True)):
            if (
                not isinstance(sheet, Folio)
                or data.shape != (len(sheet), 384)
                or not data.is_floating_point()
                or not data.isfinite().all()
            ):
                raise ValueError("Unaligned visual measurements")
            for left in range(0, len(sheet), LENGTH):
                parts.append((i, left, data[left : left + LENGTH]))
            out.append(np.empty((len(sheet), 3), np.float32))
        parts.sort(key=lambda r: len(r[2]), reverse=True)
        start = 0
        while start < len(parts):
            w = len(parts[start][2])
            batch = parts[start : start + max_positions // w]
            lengths = torch.tensor([len(x) for _, _, x in batch], device=self.device)
            keep = torch.arange(w, device=self.device)[None, :] < lengths[:, None]
            x = torch.nn.utils.rnn.pad_sequence([row[2] for row in batch], batch_first=True).to(
                device=self.device, dtype=torch.float32
            )
            if self.layer is None:
                scores = (x[..., :CENTRAL] * MEASURE) @ self.bank.T
            else:
                scores = self.layer(x, self.bank, keep)
            # A tie is broken by the earlier alphabet address.
            value, best = scores.max(-1)
            norm = torch.logsumexp(scores, -1)
            scores.scatter_(-1, best[..., None], -torch.inf)
            rival = scores.amax(-1)
            block = (
                torch.stack((best.float(), (value - norm).exp(), (rival - norm).exp()), dim=-1)
                .cpu()
                .numpy()
            )
            for (i, pos, data), line in zip(batch, block, strict=True):
                out[i][pos : pos + len(data)] = line[: len(data)]
            start += len(batch)
            del scores
        return [
            self.translate(
                page, b"".join(encode(int(v)) for v in row[:, 0]), row[:, 1].tolist(), row[:, 2].tolist()
            )
            for row, page in zip(out, original, strict=True)
        ]

    def read(self, sheet: Folio):
        return self.project([sheet], self.observe([sheet]))[0]
