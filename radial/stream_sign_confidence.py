"""Predict the risks of a wrong label and of a missing identity from visual evidence."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

import numpy as np

from .glyph_sign import PRINT
from .stream_open_sign import CODE_BYTES
from .stream_variant_reader import Reader, FIT, ROOT, PATH, RELEASE, bound
from .stream_variants import HEADER, MAGIC

DECISION = RELEASE.parent / "support/fit.json"


def support(raw):
    """Undo the count layout without expanding any of the prototype codes."""
    magic, n, m, k = HEADER.unpack_from(raw)
    if (
        magic != MAGIC
        or not 2 <= n <= k <= 4 * n
        or len(raw) != HEADER.size + n + (CODE_BYTES + 2) * k + (n + m) * 128
    ):
        raise ValueError("Expected a complete inventory")
    widths = np.frombuffer(raw, np.uint8, count=n, offset=HEADER.size)
    count = np.frombuffer(raw, "<u2", count=k, offset=HEADER.size + n)
    if not (widths.min() >= 1 and widths.max() <= 4 and widths.sum() == k and count.min() >= 1):
        raise ValueError("Damaged counts")
    return np.add.reduceat(count, np.r_[0, widths[:-1].cumsum(dtype=np.int64)], dtype=np.int32)


def measurements(best, second, p, camera, counts):
    c = np.asarray(camera, dtype=np.float64)
    if (
        c.ndim != 2
        or c.shape[1] != PRINT + 2
        or np.any(c < 0)
        or not np.allclose(c.sum(axis=1), 1, rtol=1e-6)
    ):
        raise ValueError("Expected each full camera distribution")
    stages = c[:, :PRINT]
    f = 1 / (1 + np.exp(18.0))
    a = np.clip(p, f, 1 - f)
    freq = np.log1p(counts)
    if np.any(np.asarray(counts) < 1) or not np.isfinite(a).all():
        raise ValueError("Missing inventory member")
    return np.column_stack(
        (
            best,
            best - second,
            np.log(a) - np.log1p(-a),
            stages.sum(axis=1),
            freq,
            stages,
            stages * freq[:, None],
        )
    )


def law(x, affine):
    """Columns are probability of correct, and probability of absent."""
    w = np.asarray(affine, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] != x.shape[1] + 1:
        raise ValueError("Mismatched risk function")
    z = x @ w[1:] + w[0]
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite risk estimate")
    high = np.maximum(0, z.max(axis=1, keepdims=True))
    y = np.exp(z - high)
    return y / (np.exp(-high) + y.sum(axis=1, keepdims=True))


@dataclass(frozen=True)
class Policy:
    coefficient: list
    penalty: float
    cutoff: float | None

    def __post_init__(self):
        if (
            not isfinite(self.penalty)
            or self.penalty < 0
            or (self.cutoff is not None and not isfinite(self.cutoff))
        ):
            raise ValueError("Nonfinite decision")
        w = np.asarray(self.coefficient)
        if w.shape not in ((20, 2), (5, 2)) or not np.isfinite(w).all():
            raise ValueError("Bad confidence model")

    def apply(self, x, eligible):
        estimates = law(x[:, : len(self.coefficient) - 1], self.coefficient)
        score = estimates[:, 0] - self.penalty * estimates[:, 1]
        keep = (
            eligible & (score >= self.cutoff)
            if self.cutoff is not None
            else np.zeros(len(score), dtype=bool)
        )
        return estimates, score, keep


@dataclass(frozen=True)
class Risk:
    record: object
    reading: str | None
    correct: float | None
    absent: float | None
    utility: float | None
    status: str

    @property
    def original(self):
        return self.record.original

    def public(self):
        x = self.record.public()
        p = x.pop("confidence")
        x.update(
            reading=self.reading,
            status=self.status,
            match=p,
            estimated_correct=self.correct,
            estimated_absent=self.absent,
            utility=self.utility,
        )
        return x


class Calibrated:
    def __init__(self, model, counts, policy):
        if len(model.names) != len(counts) or np.any(counts < 1):
            raise ValueError("Unaligned counts")
        self.reader = model
        self.counts = counts
        self.policy = policy

    @classmethod
    def load(cls, pin, root=ROOT):
        root = Path(root)
        fit = json.loads(bound(root / DECISION, pin))
        if fit["inventory"] != FIT:
            raise ValueError("Different base reader")
        model = Reader.load(root)
        name = model.choice.mode + ".eqv"
        sha = json.loads(bound(root / RELEASE, FIT))["files"][name]
        counts = support(bound(root / PATH / "variants" / name, sha))
        return cls(model, counts, Policy(**fit["rules"]["full"]["policy"]))

    def decide(self, r):
        if r.slot is None:
            return Risk(r, None, None, None, None, r.status)
        x = measurements(
            np.array([r.value]),
            np.array([r.next_value]),
            [r.confidence],
            [r.source.probabilities],
            self.counts[[r.slot]],
        )
        eligible = np.array([int(np.argmax(r.source.probabilities)) < PRINT and r.value > r.next_value])
        estimates, values, keep = self.policy.apply(x, eligible)
        status = ("accepted" if keep[0] else "low_confidence") if eligible[0] else r.status
        return Risk(
            r,
            self.reader.names[r.slot] if keep[0] else None,
            float(estimates[0, 0]),
            float(estimates[0, 1]),
            float(values[0]),
            status,
        )

    def predict(self, image, *, joint=None):
        return self.decide(self.reader.predict(image, joint=joint))


def cli():
    import argparse
    import torch
    from .stream_exchange import dumps
    from .stream_folio import png
    from .stream_sign_readings import native

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--calibration", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    joint = native()
    answer = Calibrated.load(args.calibration).predict(args.image.read_bytes(), joint=joint)
    args.out_dir.mkdir(exist_ok=False, parents=True)
    (args.out_dir / "original.png").write_bytes(png(answer.original.cells[0].original()))
    (args.out_dir / "original.eqg").write_bytes(dumps(joint.encode(answer.original)))
    report = json.dumps(answer.public(), ensure_ascii=False, allow_nan=False)
    (args.out_dir / "reading.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    cli()
