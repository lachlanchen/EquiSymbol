"""Return doubtful sign decisions to the image channel before language input.

No model weights change. A veto transfers the complete supplied image, never
the proposed Unicode label, back into the ordinary mixed stream. The caller
can still query or move the raw image. Typed inputs bypass this policy.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import json
from hashlib import sha256
import math

from .stream_readability import unlabelled

FILE = Path(__file__).resolve().parents[1] / "evidence/stream-v1/heritage/selective/confidence.json"
PIN = "2f7544b06a06893c50b30437a87bd82ad2c2db68f4e241795a0791b19ea93286"


@dataclass(frozen=True)
class Review:
    position: str
    score: float
    threshold: float
    assigned: bool
    original: str
    display: str


class KeepInk:
    def __init__(self, agent, threshold):
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid historical confidence threshold")
        self.agent = agent
        self.threshold = threshold

    @classmethod
    def attach(cls, agent, card, file=FILE, expected=PIN):
        """Share one existing eye, after matching the alphabet and eye release."""
        path = Path(file)
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Unknown operating point")
        data = json.loads(raw)
        parent = Path(card["assets"]["sign"]).parent
        for key, name in [("alphabet", "alphabet.json"), ("eye", "sign.safetensors")]:
            if card["bindings"][str(parent / name)] != data[key]:
                raise ValueError("Threshold for a different sign reader")
        return cls(agent, data["cuts"]["probability"])

    def apply(self, query):
        values = [query.seen] + ([query.question] if query.question is not None else [])
        if len(values) != len(query.carriers):
            raise ValueError("Expected one verified stream per input")
        receipts = list(query.carriers)
        events = []
        with self.agent.guard:
            for i, item in enumerate(values):
                sign = getattr(item.view, "sign", None)
                if sign is None:
                    continue
                if (
                    not math.isfinite(sign.score)
                    or not 0 <= sign.score <= 1.000001
                    or item.plane is None
                    or item.original is None
                ):
                    raise ValueError("Invalid sign decision or missing original pixels")
                accepted = sign.score >= self.threshold
                if not accepted:
                    # Keep the complete original, including the margins.
                    raw = unlabelled(item.original)
                    verified, meta = self.agent.joint.transfer(raw)
                    if verified.cells.fingerprint != raw.fingerprint:
                        raise ValueError("Unrecoverable pixels")
                    view = self.agent.model.camera.reader.emit(raw.project(), source="folio")
                    result = replace(
                        item, view=view, folio=raw, plane=item.original, foreground=0, covered=0
                    )
                    result.verify()
                    values[i] = result
                    receipts[i] = meta
                events.append(
                    Review(
                        ("input", "question")[i],
                        float(sign.score),
                        float(self.threshold),
                        bool(accepted),
                        item.folio.fingerprint,
                        values[i].folio.fingerprint,
                    )
                )
        return (
            replace(
                query,
                seen=values[0],
                question=values[1] if len(values) == 2 else None,
                carriers=tuple(receipts),
            )
            if any(not e.assigned for e in events)
            else query
        ), tuple(events)

    def see(self, *args, **kwargs):
        return self.apply(self.agent.see(*args, **kwargs))
