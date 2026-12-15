"""Share measured ink within a question and page. Keep original return addresses."""

from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import stream_glance_cpu as cpu, stream_print_link as metric

METHODS = ("raw", "links", "question", "passage", "centre", "rotated")
WEIGHTS = {
    "original": "0d8021720e28c729fa1eb3eef8f7ade0a33f1a41065863456f7c44089701395f",
    "more": "3d5223cd2b7c594cb539bd2e546b2241e44c55d6c32a19a7331c490180d51357",
    "together": "7167f1f5ecebad5f9338a33bfdde4cf0d7af5d68fbfb0cf1e4f7ff6f161fde94",
}
MATCHER = "e445b27be4b5981ec69b43fb26419c9a7a32e74185da5533f3832109140f7d0f"
PARAMETERS = metric.PARAMETERS + cpu.PARAMETERS


class Paper(cpu.Reader):
    """Read packed float32 parameters from an offline file. Never execute its scripts."""

    def __init__(self, version="more", path=None, lib=None):
        if version not in WEIGHTS:
            raise ValueError("Unknown reader")
        file = Path(path) if path else cpu.ROOT / "docs/bilingual.html"
        if not 1 <= file.stat().st_size <= 8 * 2**20:
            raise ValueError("Invalid edition")
        try:
            data = (
                file.read_bytes()
                .split(b'<script type="application/json" id="pack">', 1)[1]
                .split(b"</script>", 1)[0]
            )
            spec = json.loads(data)["arms"][version]
            raw = b64decode(spec["data"], validate=True)
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid reader package") from exc
        if (
            spec.get("format") != "f32"
            or spec.get("parameters") != 381666
            or sha256(raw).hexdigest() != WEIGHTS[version]
            or spec.get("data_sha256") != WEIGHTS[version]
        ):
            raise ValueError("Unknown parameters")
        self.weights = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        self.library = cpu.native() if lib is None else lib
        if self.library.code.dimensions() != self.weights.size:
            raise ValueError("Wrong visual kernel")
        self.weights.setflags(write=False)


def prepare(observation, pairs, method="centre"):
    """Operate on one vector per distinct raster, excluding all established matches."""
    if method not in METHODS:
        raise ValueError("Unknown view")
    if method == "raw" or not pairs:
        return observation
    bank, ids, q, side = observation
    if (
        bank.ndim != 2
        or bank.shape[1] != 256
        or ids.max() >= len(bank)
        or bank.dtype != np.float32
        or not 0 <= bank.min() <= bank.max() <= 1
    ):
        raise ValueError("Invalid picture")
    links = metric.shifted(pairs) if method == "rotated" else pairs
    relation = metric.collapse(ids, q, links)
    changed = side.copy()
    changed[:, 8:] = metric.runs(relation, q)
    if method == "links":
        return observation._replace(margins=changed)
    a, b = np.asarray(list(links.items()), dtype=np.int32).T
    pictures = bank.copy()
    if method == "question":
        pictures[b] = bank[a]
    elif method == "passage":
        pictures[a] = bank[b]
    else:
        pictures[a] = pictures[b] = (bank[a] + bank[b]) * np.float32(0.5)
    # Leave the address of every original observation untouched, including
    # unlinked pictures that happen to share the numerical midpoint.
    return observation._replace(pictures=pictures, margins=changed)


class Reader:
    def __init__(self, eye, match):
        self.eye = eye
        self.match = match

    @classmethod
    def load(cls, version="more", *, path=None, matcher=None):
        return cls(Paper(version, path), metric.Link.load(MATCHER, file=matcher))

    def read(self, q, p, method="centre"):
        obs = self.eye.observe(q, p)
        pairs = {} if method == "raw" else self.match.infer(obs.pictures, obs.index, obs.query)
        view = prepare(obs, pairs, method)
        result = cpu.decode(self.eye.logits(view), p)
        relation = metric.shifted(pairs) if method == "rotated" else pairs
        return result, {int(k): int(v) for k, v in relation.items()}, obs, view

    def select(self, q, p, method="centre"):
        return self.read(q, p, method)[0]
