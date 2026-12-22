"""Value forecasts and a rule for accepting a change on an observed pair."""

from pathlib import Path
from hashlib import sha256
import json
import math

from . import change_observations as obs


DIR = Path("models/glyph-stream/visual-reconsideration")
ACTIONS = ("detail", "local")


class Forest:
    """Only finite numerical features. Exported comparisons, no pickle or training library."""

    def __init__(self, spec):
        self.base = spec["base"]
        self.width = spec["width"]
        self.layers = spec["layers"]
        if not (self.width > 0 and math.isfinite(self.base) and len(self.layers) > 0):
            raise ValueError("Invalid estimator")
        for layer in self.layers:
            if not layer:
                raise ValueError("Empty tree")
            for i, (key, split, left, right, value) in enumerate(layer):
                if not (math.isfinite(split) and math.isfinite(value)):
                    raise ValueError("Invalid weight")
                if key != -1 and not (
                    0 <= key < self.width
                    and i < left < len(layer)
                    and i < right < len(layer)
                ):
                    raise ValueError("Invalid split")

    def __call__(self, x):
        if len(x) != self.width or not all(map(math.isfinite, x)):
            raise ValueError("Invalid observation vector")
        y = self.base
        for tree in self.layers:
            j = 0
            while True:
                k, t, lchild, rchild, v = tree[j]
                if k < 0:
                    y += v
                    break
                j = lchild if x[k] <= t else rchild
        return y


class Policy:
    def __init__(self, spec):
        self.toll = spec["threshold"]
        self.eyes = {k: Forest(spec[k]) for k in ACTIONS}
        self.finish = Forest(spec["check"])
        self.kind = spec["variant"]
        if not (
            math.isfinite(self.toll)
            and self.toll >= 0
            and self.kind in ("full", "blind")
        ):
            raise ValueError("Unknown policy")

    @classmethod
    def load(cls, variant, digest, folder=DIR):
        data = (folder / (variant + ".json")).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Wrong learned policy")
        policy = cls(json.loads(data))
        if policy.kind != variant:
            raise ValueError("Wrong policy variant")
        return policy

    def validate(self, v):
        if v != self.kind and (v, self.kind) != ("blank", "full"):
            raise ValueError("Incorrect observation model")

    def choose(self, row, variant="full"):
        self.validate(variant)
        x = obs.early(row, variant)
        values = {k: f(x) for k, f in self.eyes.items()}
        j = max(ACTIONS, key=values.get)
        return (j if values[j] > self.toll else "first"), values

    def check(self, row, action, variant="full"):
        self.validate(variant)
        if obs.same(row, action):
            return False, None
        v = self.finish(obs.late(row, action, variant))
        return v > 0, v
