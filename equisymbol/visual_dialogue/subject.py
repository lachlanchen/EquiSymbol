"""Question-only optical focus with optional address readback.

Exporting a patch does not depend on successful recognition. A rejected
reading has no authority to change the normal heading generator.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.visible_reply import Carrier
from . import fovea as f, shape_names as s, volume

ROOT = volume.BASE / ".local/stream-v1/visual-focus"


@dataclass(frozen=True)
class Head:
    displayed: Carrier
    text: str
    stop: str = "address"

    @property
    def complete(self):
        return True

    @property
    def raw(self):
        return self.displayed.ink

    def record(self):
        return dict(
            stop=self.stop,
            valid=True,
            text=self.text,
            feedback=[],
            raw=self.raw.fingerprint,
            shapes=1,
            visible=self.raw.fingerprint,
            size=1,
            boundaries=[],
            anonymous=len(self.displayed.unidentified),
            source="optical_address",
        )


@dataclass(frozen=True)
class Point:
    where: f.Where | None
    box: tuple | None
    crop: Glyph | None
    match: s.Reading | None

    def record(self):
        return dict(
            point=asdict(self.where) if self.where else None,
            box=list(self.box) if self.box else None,
            crop=self.crop.digest if self.crop else None,
            match=asdict(self.match) if self.match else None,
        )

    @property
    def title(self):
        if self.match is not None and self.match.title is not None:
            if self.crop is None or self.where is None or not self.where.accepted:
                raise ValueError("Unsupported visual address")
            return Head(Carrier.make(lexicon(), Folio((self.crop,))), self.match.title)
        return None

    @property
    def stream(self):
        return Folio((self.crop,)) if self.crop else None


class Locator:
    def __init__(self, network, alphabet):
        self.network = network
        self.alphabet = alphabet

    @classmethod
    def restore(cls, weights, alphabet, device="cpu", folder=ROOT):
        from safetensors.torch import load_file

        def check(name, expected):
            path = Path(folder) / name
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Unknown optical reader asset")
            return path

        network = f.PointNet()
        network.load_state_dict(
            load_file(check("point.safetensors", weights)), strict=True
        )
        return cls(
            network.eval().requires_grad_(False).to(device),
            s.Alphabet.load(check("shapes.npz", alphabet)),
        )

    def read(self, photograph, *, identify=True):
        """Input pixels only. No string, subject inventory hints or bounding boxes."""
        if min(photograph.size) < 8 or any(
            x > y for x, y in zip(photograph.size, f.spot_ink.MAX_WH, strict=True)
        ):
            return Point(None, None, None, None)
        (where,) = f.pinpoint(self.network, [photograph])
        if not where.accepted:
            return Point(where, None, None, None)
        box, crop = f.extract(photograph, where.x, where.y)
        if crop is None:
            return Point(where, None, None, None)
        match = self.alphabet.read(photograph, where.x, where.y) if identify else None
        return Point(where, box, crop, match)
