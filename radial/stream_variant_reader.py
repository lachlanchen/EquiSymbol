"""Experimental single-drawing reader. The transcription is an optional annotation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .glyph_sign import PRINT
from .stream_example_bank import Observation, PATH, ROOT, observe, restore
from .stream_folio import Folio, png
from .stream_shelf import file_hash
from .stream_variants import Choice, Confidence, Inventory

FIT = "05be4b4b3c9cdb3b4b957df8bd1fc55b7d0c3153ce5f2915923feb3bd2e56bc9"
RELEASE = Path("evidence/stream-v1/heritage/open/variants/fit.json")
EYE = "9239f88ae9fcf3c6d4118f5de9f0fefd6000eed88900e0db17d8658eeca3851b"
LABELS = "1f8481a00cfee093c417ca8639e183511f69f22ed942afda31d091bebc22e43b"


def bound(path, digest):
    if file_hash(path) != digest:
        raise ValueError("Inventory does not match this reader")
    return path.read_bytes()


@dataclass(frozen=True)
class Result:
    source: Observation
    slot: int | None
    value: float
    next_value: float
    confidence: float
    status: str
    annotation: str | None

    @property
    def original(self):
        return Folio((self.source.original,))

    def public(self):
        return dict(
            status=self.status,
            reading=self.annotation,
            confidence=self.confidence,
            box=self.source.box,
            input_sha256=self.source.original.digest,
            stream=self.original.fingerprint,
        )


class Reader:
    def __init__(self, eye, inventory, choice, rule, names):
        if eye.training or inventory.n != len(names) or len(names) != len(set(names)):
            raise ValueError("Invalid inventory")
        self.eye = eye
        self.inventory = inventory
        self.choice = choice
        self.rule = rule
        self.names = tuple(names)

    @classmethod
    def load(cls, root=ROOT):
        root = Path(root)
        fit = json.loads(bound(root / RELEASE, FIT))
        choice = Choice(**fit["selected"])
        rule = Confidence(**fit["confidence"]["rule"])
        name = choice.mode + ".eqv"
        folder = root / PATH / "variants"
        table = Inventory(bound(folder / name, fit["files"][name]))
        labels = json.loads(bound(folder / "labels.json", LABELS))
        return cls(restore(root, "all", {"weights": EYE}), table, choice, rule, labels)

    def predict(self, image, *, joint=None):
        x = observe(self.eye, image, joint)
        return self.identify(x)

    def identify(self, x):
        if x.feature is None:
            return Result(x, None, 0.0, 0.0, 0.0, "blank", None)
        slot, score, second, p = self.inventory.predict(
            x.feature[None, :],
            [min(1.0, sum(x.probabilities[:PRINT]))],
            self.choice.classifier,
            self.rule,
        )
        k = int(slot[0])
        cutoff = self.rule.threshold
        if int(np.argmax(x.probabilities)) >= PRINT:
            status = "outside"
        elif not score[0] > second[0]:
            status = "ambiguous"
        elif cutoff is None or p[0] < cutoff:
            status = "low_confidence"
        else:
            status = "accepted"
        return Result(
            x,
            k,
            float(score[0]),
            float(second[0]),
            float(p[0]),
            status,
            self.names[k] if status == "accepted" else None,
        )


def cli():
    import torch
    from .stream_exchange import dumps
    from .stream_sign_readings import native

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path, help="Single photograph, drawing or one-cell .eqg")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    joint = native()
    r = Reader.load().predict(a.image.read_bytes(), joint=joint)
    packet = dumps(joint.encode(r.original))
    a.out_dir.mkdir(parents=True, exist_ok=False)
    (a.out_dir / "original.png").write_bytes(png(r.source.original.original()))
    (a.out_dir / "original.eqg").write_bytes(packet)
    s = json.dumps(r.public(), ensure_ascii=False, allow_nan=False)
    (a.out_dir / "reading.json").write_text(s + "\n", encoding="utf-8")
    print(s)


if __name__ == "__main__":
    cli()
