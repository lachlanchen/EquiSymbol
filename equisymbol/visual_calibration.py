"""Set an evidence scale from the question's pictures before releasing a quote."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import fsum, isfinite, log
from pathlib import Path

import numpy as np

METHODS = (
    "primary",
    "common",
    "visual",
    "original",
    "mass",
    "confidence",
    "presence",
    "always",
)


def key(cell):
    return sha256(cell.rgba).hexdigest() if cell.width == cell.height == 32 else None


def density(profiles):
    """Per-mark log likelihood ratio. Equal prior on the two populations."""
    a, b = profiles
    keys = set(a) | set(b)
    if (
        None in keys
        or not a
        or not b
        or any(not isinstance(n, int) or n <= 0 for d in (a, b) for n in d.values())
    ):
        raise ValueError("Need two populated, positive histograms")
    totals = [sum(d.values()) * 2 + len(keys) for d in profiles]
    return {
        k: log((2 * b.get(k, 0) + 1) * totals[0] / ((2 * a.get(k, 0) + 1) * totals[1]))
        for k in sorted(keys)
    }


def group(weights, identities):
    c = Counter(identities)
    if not c:
        raise ValueError("Empty question")
    return int(fsum(weights.get(k, 0.0) * v for k, v in c.items()) > 0.0)


def combine(presence, confidence):
    if not isfinite(presence) or not 0 < confidence <= 1.00001:
        raise ValueError("Invalid scores")
    return float(presence) + log(float(confidence))


def quantiles(values, hits, groups):
    scores = np.asarray(values, np.float64)
    if (
        scores.ndim != 1
        or len(scores) != len(hits)
        or len(hits) != len(groups)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Missing or nonfinite calibration observations")
    out = []
    for k in range(2):
        data = np.sort(scores[np.asarray(hits, dtype=bool) & (np.asarray(groups) == k)])
        n = len(data)
        rank = (8 * (n + 1)) // 100
        cut = float(data[rank - 1]) if rank else None
        out.append(
            dict(
                count=n,
                rank=rank,
                cut=cut,
                below=0 if cut is None else int(sum(data < cut)),
            )
        )
    return out


def allow(score, cutoff):
    if not isfinite(score) or cutoff is not None and not isfinite(cutoff):
        raise ValueError("Nonfinite decision")
    return cutoff is None or score >= cutoff


def indicators(group_id, scores, cuts):
    g = group_id
    if g not in (0, 1):
        raise ValueError("Incorrect visual group")
    conf = scores["confidence"]
    hit = scores["separated"]
    present = scores["separated_presence"]
    product = combine(present, conf)
    return dict(
        primary=allow(product, cuts["product"][g]),
        common=allow(product, cuts["common"]),
        visual=allow(hit, cuts["hit"][g]),
        original=allow(hit, cuts["original"]),
        mass=allow(conf, cuts["mass"][g]),
        confidence=allow(conf, cuts["confidence"]),
        presence=allow(present, cuts["presence"]),
        always=True,
    )


def calibrate(observed, assigned, existing):
    hit = np.asarray(observed["truth"]) == 0
    data = {
        "hit": observed["separated"],
        "mass": observed["confidence"],
        "product": [
            combine(a, b)
            for a, b in zip(
                observed["separated_presence"], observed["confidence"], strict=True
            )
        ],
    }
    full = {name: quantiles(v, hit, assigned) for name, v in data.items()}
    cuts = {k: [row["cut"] for row in groups] for k, groups in full.items()}

    def lower(pair):
        return min(pair) if None not in pair else None

    cuts.update(
        common=lower(cuts["product"]),
        original=existing["separated"]["threshold"],
        presence=existing["separated_presence"]["threshold"],
        confidence=existing["confidence"]["threshold"],
    )
    cuts["common_hit"] = lower(cuts["hit"])
    return cuts, full


@dataclass(frozen=True)
class Filter:
    density: dict
    cuts: dict

    def assign(self, question):
        return group(self.density, map(key, question.cells))

    @classmethod
    def load(cls, manifest, expected):
        data = Path(manifest).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError("Incorrect calibration manifest")
        record = json.loads(data)
        raw = (Path(manifest).parent / "group.json").read_bytes()
        if sha256(raw).hexdigest() != record["weight"]:
            raise ValueError("Wrong question profile")
        weights = json.loads(raw)
        if not weights or not all(
            isfinite(v) and len(k) == 64 for k, v in weights.items()
        ):
            raise ValueError("Bad profile values")
        return cls(weights, record["cuts"])
